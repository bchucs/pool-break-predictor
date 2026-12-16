"""Reference ball colors (standard American 8-ball set), RGB 0..255.

Real sets vary (Aramith vs cheap bar sets, cloth reflections, white balance),
so these are starting points; calibrate.py-style tuning from real photos would
replace them.
"""

BALL_RGB = {
    "1": (245, 200, 20),   # yellow
    "2": (20, 50, 170),    # blue
    "3": (210, 30, 30),    # red
    "4": (90, 30, 130),    # purple
    "5": (245, 110, 20),   # orange
    "6": (10, 120, 60),    # green
    "7": (120, 30, 30),    # maroon
    "8": (15, 15, 15),     # black
}
for _i in range(9, 16):
    BALL_RGB[str(_i)] = BALL_RGB[str(_i - 8)]
BALL_RGB["cue"] = (245, 245, 235)
