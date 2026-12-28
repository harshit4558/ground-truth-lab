# ContextWorld: the 9 tasks in easy language

Revision notes, filled in one task at a time. The full plan is in [`20_CONTEXTWORLD_PLAN.md`](../planning/20_CONTEXTWORLD_PLAN.md).

## Progress

| # | Task | Hidden thing | Notes |
|---|---|---|---|
| 1 | Speed | How far the dot moves per command | [Done](#task-1-speed) |
| 2 | Action delay | How late the dot reacts | To do |
| 3 | Door | Whether the door lets the dot through | To do |
| 4 | Portal exit | Which exit the portal leads to | To do |
| 5 | Pusher displacement | How far the pusher moves per command | To do |
| 6 | Contact friction | Grip between the pusher and the block | To do |
| 7 | Motion damping | How quickly the block slows down | To do |
| 8 | Arm mass | How heavy the robot arm is | To do |
| 9 | Gripper carry | Whether the closed gripper carries the cube | To do |

## The idea behind every task

> "Watch what happened, work out the hidden thing, predict what happens next." (Claude)

- **Given:** pictures and commands.
- **Secret:** one hidden thing. It is in the data files, but the model must never see it.
- **Predict:** the next picture (as a list of numbers that describes it, not a drawing).
- **Training:** the model predicts, sees the real next picture, and corrects itself. This repeats many times.
- **Exam:** the model only predicts. It no longer learns.
- **Our approach:** one model design, trained separately for each task.

---

## Task 1: Speed

### Quick revision
- A dot moves around two rooms. Some dots are slow and some are fast, but they all look the same.
- The rule of the game: **distance moved = command x speed**.
- The model sees 3 pictures and the commands between them, then gets the next command.
- It predicts **where the dot will be next**. It does not answer with the speed.
- The exam has 300 scenes x 3 speeds = **900 questions**.
- A question scores a point if the **true past** gives the **closest** prediction.
- Best known result: 98.4 % accuracy, 0.030 NRE. It is one of the easier tasks.

### The scene

```
+-----------+-----------+
|           |           |
|   ●       |           |
|                       |   <- gap in the wall = door
|           |           |
|           |           |
+-----------+-----------+
   Room 1      Room 2
```

The dot is the only thing that moves. For Speed, the wall and door are mostly background. Action delay, Door and Portal exit use the same two rooms.

### The toy car story
Many remote-control cars look the same, but some are slow and some are fast.

1. **Watch:** I press the button, and the car moves a tiny bit.
2. **Think:** this must be a slow car.
3. **Question:** I will press again. Where will it stop?
4. **Answer:** just a tiny bit further.

### What a command is
Two numbers, each from -1 to 1. They say which way to move and how much.

| Command | Slow dot (speed 3) | Fast dot (speed 7) |
|---|---|---|
| (1, 0), a full press | moves 3 | moves 7 |
| (0.5, 0), a half press | moves 1.5 | moves 3.5 |

The model needs the pictures **and** the commands. A move of 3 could be a slow dot with a full press (1 x 3) or a faster dot with a half press (0.5 x 6).

### What data we get

| Pile | What is in it | How we use it |
|---|---|---|
| Training | 16,384 clips: 32 speeds from 2.6 to 7.9, 512 clips each | Learn from it |
| Ordinary clips | 10,000 clips of the original two-room game | Learn the basics |
| Development (practice exam) | 300 questions per speed | Choose our best version |
| Test (real exam) | 900 questions at speeds 3.4, 4.8 and 6.9 | Open once, at the end |

The three Test speeds are never in the training clips, so the model cannot just remember them.

| In each clip | Can the model see it? |
|---|---|
| Pictures | Yes |
| Commands | Yes |
| Distance moved | Only by comparing the pictures |
| Speed | **No, this is the secret** |

### One question, start to finish

> Picture 1 → commands → Picture 2 → commands → Picture 3 (now) → **next commands** → Picture 4 = ?

There are 5 small commands between two pictures.

Example with made-up numbers:
1. A full press moved the dot from 10 to 15, then from 15 to 20.
2. So the speed is 5.
3. The next command is a half press: 0.5 x 5 = 2.5.
4. Prediction: the dot will be at **22.5**.

### How it is marked
Take one scene: the dot is at 100 and the next command is 5 full presses right.

| True speed | Real landing spot |
|---|---|
| 3.4 | 117 |
| 4.8 | 124 |
| 6.9 | 134.5 |

The model predicts three times, each time after watching a different past. It is never told which past is the true one. Picture 3 is the same in all three.

If the true speed is 4.8, the real spot is 124 (the predictions are made up):

| Past it watched | Prediction | Off by |
|---|---|---|
| Slow (3.4) | 118 | 6 |
| **Medium (4.8), the true past** | **123** | **1, the closest: 1 point** |
| Fast (6.9) | 133 | 9 |

- It must be the **closest** of the three, not just close.
- A model that ignores the past says the same thing three times, so it never scores.
- The real marking compares number summaries of the pictures, not positions. The idea is the same.
- **NRE** also checks how accurate the predictions are. Lower is better.

### Quotes that made it click
Quotes marked "me" have the spelling tidied.

> "We see how much the command button was pressed, giving the (x, y), and then with that command the final position. That is what we are given in training." (me)

> "For each question it's given three pasts: slow, medium and fast. Now it has to predict the position of each with the next command." (me)

> "If it moved a little before, it will move a little again. If it moved a lot, it will move a lot again." (Claude)

> "The two rooms are just the playground." (Claude)

> "Given: pictures + commands. Secret: the speed. Predict: the next picture." (Claude)

> "Did watching the correct past help the model most?" (Claude)

### Easy to mix up
- **"The model is given the speed."** No. It has to work it out from the pictures and commands.
- **"The model predicts the speed."** No. It predicts the next picture. We only use the speed to set up and mark the question.
- **"The dot is always pushed the same way."** No. Commands can change direction and size.

### Still to check
We have not opened the Speed data yet. The facts above come from the authors' settings, code and paper.
- How long each training clip is.
- How varied the commands really are.
- Which speeds the practice exam uses.
