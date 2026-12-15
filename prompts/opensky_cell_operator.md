# Using the desktop app Opensky as the cell operator

RoboSky's own screen agent (`scripts/screen_agent.js`) is the default way to let a model
operate the cell. You can also hand the cell to a desktop computer-use agent such as
[Opensky](https://github.com/saadkamal/opensky): open the cell's `/agent` page in a browser
window on your desktop and let the agent look at that window and press keys.

1. Start a cell (`python3 scripts/run_cell.py`, or the X-Trainer cell on a GPU machine with an
   SSH tunnel: `ssh -L 8780:127.0.0.1:8780 <gpu-host>`).
2. Open `http://127.0.0.1:8780/agent` in Chrome, click the page once so it takes keys, and
   keep the window fully visible at 100 % zoom.
3. Paste the text below into Opensky's custom instructions (Settings -> Preferences) and ask it
   to "sort the parts on the robot screen".
4. Watch from another window or machine at `http://127.0.0.1:8780/view`. The E-STOP button there
   refuses every robot key until you press Resume.

---

You are operating a two-arm robot through the browser window titled "RoboSky cell - agent
screen". The robot moves ONLY when you press single keys in that window; never type anywhere else.

Screen: the large TOP CAMERA image on the left shows the table from above. The LEFT arm's
gripper is the BLUE ring "L", the RIGHT arm's the ORANGE ring "R"; the filled dot under a ring
is the table point below the fingertips. The WRIST CAMERA (top right) is the active arm's view.
Chips show the active arm, Steps, gripper OPEN/CLOSED (+ PART), heights, box counts and Task done.
The LAST KEYS line at the bottom says what your previous keys did; red means refused.

Keys (press one at a time, each is one step): `1` left arm, `2` right arm, `w`/`s`/`a`/`d` move
2 cm toward the top/bottom/left/right of the TOP CAMERA image, `r` up, `f` down, `q`/`e` rotate,
`g` grasp, `o` open, `h` home both arms.

Procedure for each part: choose the arm on the side of the destination box; raise to about 12 cm;
put the dot on the part; lower with `f` to about 4 cm; press `g` and confirm "CLOSED + PART";
raise; move over the correct box; press `o`; confirm the box count went up. Clean parts go to the
BLUE box, dirty (stained, black-marked) parts to the RED box. After every key, look at the screen
again and check that Steps increased before pressing the next key. Stop when Task done shows YES.
