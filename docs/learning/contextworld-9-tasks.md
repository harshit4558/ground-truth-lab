# ContextWorld: the 9 tasks in easy language

Revision notes, filled in one task at a time. The full plan is in [`20_CONTEXTWORLD_PLAN.md`](../planning/20_CONTEXTWORLD_PLAN.md).

## Progress

| # | Task | Hidden thing | Notes |
|---|---|---|---|
| 1 | Speed | How far the dot moves per command | [Done](#task-1-speed) |
| 2 | Action delay | How late the dot reacts | [Done](#task-2-action-delay) |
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

---

## Task 2: Action delay

### Quick revision
- The same dot and two rooms as Speed, but now the dot **reacts late**, like lag in a video game.
- The secret is the lag: **0 to 10 steps**. The dot's speed is the same in every clip.
- **1 step = 1 command.** A picture is taken every 5 steps, on a fixed clock. It does not wait for the dot.
- A late dot has not gone as far when the picture is taken. **Missing distance = lag.**
- The model watches **7 pictures** and predicts the **8th**.
- After 5 presses: **distance = 5 - lag**, never below 0.
- A question scores a point if the guess is **closest to the true ending**.
- Best known result: 100 % accuracy, 0.006 NRE. We can only tie the accuracy and try to beat the NRE.

### What the lag does
Commands wait in a queue. With a lag of 3, each one happens 3 steps later, in the same order. None are lost.

If I press right and then switch to up, a late dot keeps going right for a while and overshoots the turn. That waiting time is the action delay.

### How a picture shows the lag
Example with made-up distances: I press up 5 times, then nothing. Each press moves the dot 1.

| Step | Command | Dot with no lag | Dot with lag 2 |
|---|---|---|---|
| 0 | | **Picture 1: at 0** | **Picture 1: at 0** |
| 1 | up | 1 | waiting |
| 2 | up | 2 | waiting |
| 3 | up | 3 | 1 |
| 4 | up | 4 | 2 |
| 5 | up | **Picture 2: at 5** | **Picture 2: at 3** |

The late dot is 2 short, so its lag is 2. For lags above 5, Picture 2 shows no movement, so the model needs the later pictures. That is the likely reason this task gives 7 pictures and not 3.

### What data we get

| Pile | What is in it |
|---|---|
| Training | 5,120 scenes x 11 lags = 56,320 clips |
| Ordinary clips | The same 10,000 two-room clips as in Speed |
| Test (real exam) | 300 new scenes x 11 lags = 3,300 questions |

**One scene = 11 clips.** They have the same starting point and the same commands. Only the lag changes.

> Pic 1 → 5 cmds → Pic 2 → 5 cmds → ... → Pic 7 (now) → 5 cmds → Pic 8 = ?

The model sees the pictures and commands. It never sees the lag.

### Training and exam
1. The model watches pictures 1 to 7 and the commands.
2. It guesses picture 8.
3. **Training only:** we reveal the real picture 8, and it learns from its mistake.

One full pass through the clips is an **epoch**. The paper's setup uses 10. When training stops, the model at that moment is the finished model.

### How it is marked
By picture 7 the dot is back at its start, standing still, with no old commands waiting. So the current picture gives nothing away. Then come 5 presses, up or down.

| Lag | 0 | 1 | 2 | 3 | 4 | 5 to 10 |
|---|---|---|---|---|---|---|
| Distance moved | 5 | 4 | 3 | 2 | 1 | 0 |

There are only 6 different endings. If the true lag is 2, the right answer is 3:

| The model guesses | Closest ending | Point? |
|---|---|---|
| 2.8 | 3 | Yes |
| 4.1 | 4 | No |

- Each of the 6 endings counts equally. Always giving the same answer scores about 1 in 6.
- **Different from Speed:** Speed compares three pasts against one real ending. Action delay compares one guess against all the possible endings.
- The exam also asks for pictures 9 and 10, but the main accuracy uses only picture 8.

### Quotes that made it click
Quotes marked "me" have the spelling tidied.

> "From the point I want it to go up I will command up, but because of lag it won't get to the up for some time. That time is the action delay." (me)

> "One scene has 11 clips, each with a different lag, but the same starting point and commands." (me)

> "1 command is given in 1 step." (me)

> "It doesn't wait for the dot to move or finish." (Claude, on the camera)

> "It's like a flashcard: the answer is on the back, but you guess before you flip it." (Claude, on training)

### Easy to mix up
- **"Speed and Action delay use the same clips."** No. Each has its own clips, with one secret each. They share only the ordinary clips.
- **"The picture is taken when the dot stops."** No. It is taken right after the 5th command.
- **"The model can't predict picture 8 in training because it is in the clip."** We hide it first, then reveal it.
- **"The last clip gives the answer."** No. Every clip improves the model a little.

### Still to check
We have not opened this data yet. The facts come from the authors' settings, code and dataset page.
- The exact commands in the pictures the model watches.
- How long each training clip is.
