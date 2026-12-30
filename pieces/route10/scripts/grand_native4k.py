"""Build standalone UHD renderer from the Route 10 solar scene and score."""

from pathlib import Path
from shutil import copyfile
import grand_all_video as solar

out = solar.WORK.parent / "native"
out.mkdir(exist_ok=True)


def build(file, changes):
    src = (solar.WORK / file).read_text()
    for old, new in changes:
        assert old in src, old
        src = src.replace(old, new)
    (out / file).write_text(src)


if __name__ == "__main__":
    solar.export()
    solar.renderer()
    copyfile(solar.WORK / "notes.json", out / "notes.json")
    build(
        "concert.py",
        [
            ("1920", "3840"),
            ("1080", "2160"),
            ("KT = 842", "KT = 1684"),
            ("SPEED = 480.", "SPEED = 960."),
            ("CELL = 4 ", "CELL = 8 "),
            ("grid: 1/4", "grid: 1/8"),
            ("170.0", "340.0"),
            ("(KT - yf) / 150", "(KT - yf) / 300"),
            ("0.9 * hh), 9.0), 2.0", "0.9 * hh), 18.0), 4.0"),
            ("-16.0) / 80", "-32.0) / 160"),
            (
                "envs_ptr, 270, 480, xf + rx * 90, yf + ry * 90",
                "envs_ptr, 540, 960, xf + rx * 180, yf + ry * 180",
            ),
            (
                "envh_ptr, 540, 960, xf - nx * 22, yf - ny * 22",
                "envh_ptr, 1080, 1920, xf - nx * 44, yf - ny * 44",
            ),
            ("yb - yf, 0.0) / 70", "yb - yf, 0.0) / 140"),
            ("d + 0.8) / 0.9", "d + 1.6) / 1.8"),
            ("ybot - 10", "ybot - 20"),
            ("SPEED).float() + 1.5", "SPEED).float() + 3.0"),
            ("230, 330", "460, 660"),
            ("lift=40.0", "lift=80.0"),
            ("sub: int = 5", "sub: int = 8"),
            ("blur(light, 0.6) * 1.6", "blur(light, 1.2) * 6.4"),
            ("self.rb = 120", "self.rb = 240"),
            ("/ 40)", "/ 80)"),
            ("KT - 4 - yk", "KT - 8 - yk"),
            ("long()], 1.2", "long()], 2.4"),
            ("KT - 3:KT + 2", "KT - 6:KT + 4"),
            ("* LINE_ROWS", "* LINE_ROWS.repeat_interleave(2,dim=1)"),
            ("e2 = F.avg_pool2d(emit[None], 2)", "e2 = F.avg_pool2d(emit[None], 4)"),
            ('"slow", "-crf"', '"fast", "-crf"'),
            (
                '"-pix_fmt", "yuv420p"',
                '"-vf","scale=out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int","-colorspace","bt709","-color_trc","bt709","-color_primaries","bt709","-pix_fmt","yuv420p"',
            ),
        ],
    )
    # Preserve world units, but evaluate the key geometry at every UHD sample.
    build(
        "concert_stage.py",
        [
            (
                "ids = np.zeros_like(x, dtype=np.int64)",
                "ids = np.zeros_like(x, dtype=np.int64)\n        x,y,h = x/2,y/2,h/2",
            ),
            ("in self.keys.items():", "in self.keys.items():\n            a,b=a/2,b/2"),
            ("x / self.w", "2*x / self.w"),
            ("mid / self.w", "2*mid / self.w"),
        ],
    )
    build(
        "ball_stage.py",
        [
            ("radius = 310", "radius = 620"),
            ("cx, cy = 1496, 402", "cx, cy = 2992, 804"),
            ("wash = spot(x", "x,y=x/2,y/2\n        wash = spot(x"),
            ("x - cx - 40", "x - cx/2 - 40"),
            ("y - cy - 331", "y - cy/2 - 331"),
            ("x[patch] - a", "x[patch] - a/2"),
            ("y[patch] - b", "y[patch] - b/2"),
            ("cy - 310 : cy + 310, cx - 310 : cx + 310", "cy - 620 : cy + 620, cx - 620 : cx + 620"),
            ("* 2 / self.w", "* 4 / self.w"),
            ("* 2 / self.h", "* 4 / self.h"),
            ("y[self.region[1:]] - cy", "y[self.region[1:]] - cy/2"),
        ],
    )
    build(
        "solar_stage.py",
        [
            ("u = (x - 960)", "x,y=x/2,y/2\n        u = (x - 960)"),
            ("2 * u / self.w", "4 * u / self.w"),
            ("2 * v / self.h", "4 * v / self.h"),
            ("0.29 * y / self.top", "0.58 * y / self.top"),
            ("2:802, cx - 400 : cx + 400", "4:1604, 2*cx - 800 : 2*cx + 800"),
            ("400x400 grid with a 2 px cell", "800x800 grid with a 2 px cell"),
            ("-399:401:2, -399:401:2", "-399.5:400.5:1, -399.5:400.5:1"),
            ("2, 400, 400", "2, 800, 800"),
            ("size=(800, 800)", "size=(1600, 1600)"),
            ("fire[None], 8", "fire[None], 16"),
            ("plane[None], 8", "plane[None], 16"),
        ],
    )
