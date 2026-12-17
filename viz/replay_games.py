"""Play bot games from break layouts and write an animated HTML replay.

Usage:
  uv run python viz/replay_games.py --seeds 5 12 --group solids --out reports/replay.html
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd
import pooltool as pt

from core import bot
from core.bot import SKILLS, SOLIDS, STRIPES, choose, judge, layout_from_break, simulate
from core.layout_score import MOUTH, L, R, W


def shot_frames(balls, cue_xy, V, phi, a, b, fps=30):
    objs = {"cue": pt.Ball.create("cue", xy=tuple(cue_xy))}
    for k, xy in balls.items():
        objs[k] = pt.Ball.create(k, xy=tuple(xy))
    system = pt.System(table=bot._TABLE, balls=objs, cue=pt.Cue.from_game_type(pt.GameType.EIGHTBALL))
    system.strike(V0=V, phi=phi, a=a, b=b, theta=0.0)
    shot = pt.simulate(system, engine=bot._ENGINE, max_events=5000)
    pt.continuize(shot, dt=1 / fps, inplace=True)
    frames = {}
    for k, ball in shot.balls.items():
        rvw, s, t = ball.history_cts.vectorize()
        frames[k] = [None if si in (4, 6) else [round(float(r[0, 0]), 4), round(float(r[0, 1]), 4)] for r, si in zip(rvw, s)]
    n = max(len(v) for v in frames.values())
    for k, v in frames.items():  # pad to the same length with the last state
        frames[k] = v + [v[-1]] * (n - len(v))
    return frames


def play_recorded(balls, cue, group_a, skill, seed, max_shots=120):
    rng = np.random.default_rng(seed)
    sigma = math.radians(SKILLS[skill]["phi_deg"])
    groups = {"A": group_a, "B": STRIPES if group_a is SOLIDS else SOLIDS}
    balls = {k: np.asarray(v, float) for k, v in balls.items()}
    player, shots = "A", []
    for n in range(max_shots):
        group = groups[player]
        plan = choose(balls, cue, group, groups["B" if player == "A" else "A"], sigma)
        s = SKILLS[skill]  # same error draws, in the same order, as bot.execute
        phi = plan.phi + rng.normal(0, s["phi_deg"])
        V = plan.V * (1 + rng.normal(0, s["v"]))
        a = float(np.clip(plan.a + rng.normal(0, s["tip"]), -0.5, 0.5))
        b = float(np.clip(plan.b + rng.normal(0, s["tip"]), -0.5, 0.5))
        out = simulate(balls, plan.cue, V, phi, a, b)
        res = judge(out, group, balls, plan.pocket)
        kind = "safety" if plan.notes.get("safety") else ("pot" if plan.pocket else "no shot: roll into a ball")
        shots.append({
            "player": player, "group": "solids" if group is SOLIDS else "stripes",
            "ball_in_hand": cue is None, "kind": kind, "target": plan.target, "pocket": plan.pocket,
            "p": round(plan.p, 2), "speed": round(plan.V, 1), "b": round(plan.b, 2), "a": round(plan.a, 2),
            "result": res, "pocketed": sorted(out.pocketed),
            "frames": shot_frames(balls, plan.cue, V, phi, a, b),
        })
        other = "B" if player == "A" else "A"
        if res in ("win", "loss"):
            return (player if res == "win" else other), shots
        balls = out.balls
        if res == "continue":
            cue = out.cue
        elif res == "turnover":
            cue, player = out.cue, other
        else:
            cue, player = None, other
    return None, shots


HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Bot game replays</title><style>
body{font-family:-apple-system,sans-serif;margin:20px;color:#222;background:#fafafa}
#wrap{display:flex;gap:20px;flex-wrap:wrap;align-items:flex-start}
canvas{border-radius:14px;max-width:100%}
button,select{font-size:14px;padding:5px 10px;margin:2px}
#info{font-size:14px;line-height:1.5;min-width:260px;max-width:360px}
#log{font-size:12px;max-height:330px;overflow:auto;border-top:1px solid #ddd;margin-top:8px;padding-top:6px}
#log div{cursor:pointer;padding:1px 3px}#log div.cur{background:#ffe9a8}
</style></head><body>
<h1 style="font-size:20px;margin:0 0 6px">Bot game replays</h1>
<p style="margin:0 0 12px;font-size:14px">Semipro bot vs itself after a simulated break. Player A is at the table first. Head rail on the left.
Use the buttons or arrow keys: left/right = previous/next shot, space = play/pause.</p>
<div><select id="game"></select>
<button id="prev">&#9664; prev</button><button id="play">play</button><button id="next">next &#9654;</button>
<button id="auto">play whole game</button>
speed <select id="spd"><option>0.5</option><option selected>1</option><option>2</option><option>4</option></select></div>
<div id="wrap"><canvas id="c"></canvas><div id="info"><div id="hdr"></div><div id="shot"></div><div id="log"></div></div></div>
<script>
const DATA = __DATA__;
const W=__W__, L=__L__, R=__R__, MOUTH=__MOUTH__;
const COL={1:"#f2c200",2:"#1f4fd1",3:"#d8261c",4:"#6a2c91",5:"#f27a1a",6:"#1d8a3a",7:"#7a1f1f",8:"#111"};
const S=420, PAD=24, cv=document.getElementById('c'), ctx=cv.getContext('2d');
const dpr=window.devicePixelRatio||1; cv.width=(L*S+2*PAD)*dpr; cv.height=(W*S+2*PAD)*dpr;
cv.style.width=(L*S+2*PAD)+'px'; cv.style.height=(W*S+2*PAD)+'px'; ctx.scale(dpr,dpr);
let g=0, k=0, f=0, playing=false, auto=false, last=0;
const sel=document.getElementById('game');
DATA.forEach((d,i)=>{const o=document.createElement('option');o.value=i;o.text=`Game ${i+1}: break ${d.seed}, A = ${d.group_a}, winner ${d.winner||'none'} (${d.shots.length} shots)`;sel.appendChild(o)});
function xy(p){return [PAD+p[1]*S, PAD+(W-p[0])*S]}
function drawBall(id,p){const [x,y]=xy(p), r=R*S;
  if(id==='cue'){ctx.fillStyle='#fbfbf2';ctx.beginPath();ctx.arc(x,y,r,0,7);ctx.fill();ctx.strokeStyle='#999';ctx.stroke();return}
  const n=+id, c=COL[n<=8?n:n-8];
  ctx.save();ctx.beginPath();ctx.arc(x,y,r,0,7);ctx.clip();
  if(n<=8){ctx.fillStyle=c;ctx.fillRect(x-r,y-r,2*r,2*r)}else{ctx.fillStyle='#fff';ctx.fillRect(x-r,y-r,2*r,2*r);ctx.fillStyle=c;ctx.fillRect(x-r,y-r*0.55,2*r,1.1*r)}
  ctx.restore();ctx.fillStyle='#fff';ctx.beginPath();ctx.arc(x,y,r*0.5,0,7);ctx.fill();
  ctx.fillStyle='#000';ctx.font='bold 10px sans-serif';ctx.textAlign='center';ctx.fillText(id,x,y+3.5)}
function draw(){const sh=DATA[g].shots[k], fr=sh.frames;
  ctx.fillStyle='#5b3a1e';ctx.fillRect(0,0,L*S+2*PAD,W*S+2*PAD);
  ctx.fillStyle='#1f7a4a';ctx.fillRect(PAD,PAD,L*S,W*S);
  ctx.strokeStyle='#ffffff40';ctx.beginPath();ctx.moveTo(PAD+L/4*S,PAD);ctx.lineTo(PAD+L/4*S,PAD+W*S);ctx.stroke();
  ctx.fillStyle='#000';MOUTH.forEach(m=>{const [x,y]=xy(m);ctx.beginPath();ctx.arc(x,y,0.055*S,0,7);ctx.fill()});
  const n=fr.cue.length, i=Math.min(Math.floor(f),n-1);
  if(sh.pocket){const tgt=fr[sh.target][0], m=MOUTH[["lb","rb","lc","rc","lt","rt"].indexOf(sh.pocket)];
    if(tgt){const a=xy(tgt),b=xy(m);ctx.setLineDash([5,5]);ctx.strokeStyle='#ffffff90';ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();ctx.setLineDash([])}}
  ctx.strokeStyle='#ffffff55';ctx.lineWidth=1.5;ctx.beginPath();let st=false;
  for(let j=0;j<=i;j++){const p=fr.cue[j];if(!p)break;const [x,y]=xy(p);st?ctx.lineTo(x,y):ctx.moveTo(x,y);st=true}ctx.stroke();ctx.lineWidth=1;
  for(const id in fr){const p=fr[id][i];if(p)drawBall(id,p)}
}
const RES={continue:"made it, keeps shooting",turnover:"missed / no ball, other player's turn",foul:"FOUL, ball in hand for opponent",win:"WINS the game",loss:"LOSES the game (8-ball)"};
function info(){const d=DATA[g], sh=d.shots[k];
  document.getElementById('hdr').innerHTML=`<b>Break ${d.seed}</b> &middot; A has <b>${d.group_a}</b>, B has ${d.group_a=='solids'?'stripes':'solids'} &middot; winner: <b>${d.winner||'none'}</b>`;
  const what=sh.kind=='pot'?`pot the <b>${sh.target}</b> in <b>${sh.pocket}</b> (est. make ${Math.round(sh.p*100)}%)`:sh.kind=='safety'?`safety off the <b>${sh.target}</b>`:sh.kind;
  const spin=sh.b>0.05?'follow':sh.b<-0.05?'draw':'stun';
  document.getElementById('shot').innerHTML=`<p><b>Shot ${k+1}/${d.shots.length}</b> &middot; Player ${sh.player} (${sh.group})${sh.ball_in_hand?' &middot; <b>ball in hand</b>':''}<br>Plan: ${what}<br>Stroke: speed ${sh.speed} m/s, ${spin}${Math.abs(sh.a)>0.05?(sh.a>0?' + right':' + left')+' side':''}<br>Pocketed: ${sh.pocketed.join(', ')||'nothing'}<br>Result: <b>${RES[sh.result]}</b></p>`;
  const log=document.getElementById('log');log.innerHTML='';
  d.shots.forEach((s,j)=>{const e=document.createElement('div');e.className=j==k?'cur':'';
    e.textContent=`${j+1}. ${s.player} ${s.kind=='pot'?s.target+'→'+s.pocket:s.kind=='safety'?'safety '+s.target:'roll'} : ${s.result}`;
    e.onclick=()=>{k=j;f=0;playing=true;auto=false;info()};log.appendChild(e)});}
function tick(t){const dt=(t-last)/1000;last=t;
  if(playing){f+=dt*30*parseFloat(document.getElementById('spd').value);const n=DATA[g].shots[k].frames.cue.length;
    if(f>=n-1){f=n-1;if(auto&&k<DATA[g].shots.length-1){k++;f=-15;info()}else{playing=false}}}
  draw();requestAnimationFrame(tick)}
function go(dk){k=Math.max(0,Math.min(DATA[g].shots.length-1,k+dk));f=0;playing=true;auto=false;info()}
document.getElementById('prev').onclick=()=>go(-1);document.getElementById('next').onclick=()=>go(1);
document.getElementById('play').onclick=()=>{if(f>=DATA[g].shots[k].frames.cue.length-1)f=0;playing=!playing};
document.getElementById('auto').onclick=()=>{k=0;f=0;playing=true;auto=true;info()};
sel.onchange=()=>{g=+sel.value;k=0;f=0;playing=true;auto=false;info()};
document.onkeydown=e=>{if(e.key=='ArrowRight')go(1);if(e.key=='ArrowLeft')go(-1);if(e.key==' '){e.preventDefault();document.getElementById('play').click()}};
info();requestAnimationFrame(t=>{last=t;f=0;playing=true;tick(t)});
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--breaks", default="data/breaks_100k")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--group", choices=["solids", "stripes", "both"], default="both",
                    help="both = play each break once with A on solids and once on stripes (as the labels do)")
    ap.add_argument("--skill", default="semipro")
    ap.add_argument("--game-seed", type=int, default=0)
    ap.add_argument("--out", default="reports/replay.html")
    a = ap.parse_args()
    df = pd.read_parquet(a.breaks).set_index("seed", drop=False)
    games = []
    for s in a.seeds:
        row = df.loc[s].to_dict()
        balls, cue = layout_from_break(row)
        for gname in (["solids", "stripes"] if a.group == "both" else [a.group]):
            grp = SOLIDS if gname == "solids" else STRIPES
            winner, shots = play_recorded(balls, cue, grp, a.skill, seed=s * 100 + a.game_seed)
            games.append({"seed": s, "group_a": gname, "winner": winner, "shots": shots})
            print(f"break {s}, A on {gname}: winner {winner}, {len(shots)} shots")
    html = (HTML.replace("__DATA__", json.dumps(games, separators=(",", ":")))
            .replace("__W__", str(W)).replace("__L__", str(L)).replace("__R__", str(R))
            .replace("__MOUTH__", json.dumps(MOUTH.tolist())))
    with open(a.out, "w") as f:
        f.write(html)
    print("->", a.out)


if __name__ == "__main__":
    main()
