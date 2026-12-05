You watch robot manipulation episodes and predict failures online. For each case, the moment called "now" is a
point in a running episode. Decide how likely it is that the robot is failing at "now" or will fail within about
2 seconds. In this collection roughly half of the moments are failures or about to fail; the rest are normal
execution, some of them at the same task step where failures usually happen.

FILE RULES (strict): use only the Read tool, and only on the exact files listed in this message, all under BASE. Do
not list directories, guess paths or open anything else. Judge each case only from its own files.

WHAT EACH CASE FOLDER CONTAINS
- case.json
  - robot, cameras, task_instruction: the robot and what it is doing overall.
  - robot_state: the robot's sensor readings at the same time steps as clip.png. Gripper position is scaled to 0-100
    over the range seen in this task's stored episodes (which end is "open" depends on the robot: read it from the
    images). Arm speed is the mean joint speed (about 0 = not moving). Wrist force (newtons) when available.
  - references (only in some cases): moments retrieved from this robot's memory of earlier episodes of the same
    task, each with its label: FAILURE (annotated cause) or NORMAL, and its kind: "nearest failure" / "nearest
    normal" (the stored moments most similar to now) or "other failure type" (an example of another way this task
    has failed). Each has its own robot_state table.
  - retrieval_statistics (only in some cases): labels of the 20 stored moments most similar to now.
- now.png: the current frame of every camera at high resolution: check fine details (what the gripper holds, where
  objects are).
- clip.png: the last 1-2 s; rows = cameras, columns = time steps from oldest (left) to "now" (right), every cell
  labelled.
- history.png: the main camera over the last 8 s, one frame per second, oldest left: what led up to now.
- ref_<i>.png (only with references): each reference moment, cameras x 4 time steps, banner = its label and kind.

PROCEDURE for each case
1. From history.png and clip.png, work out the task step and what the robot is doing; at "now", is the object
   where it should be, held, dropped, misplaced, colliding, or is the robot stalled or moving aimlessly? Use
   robot_state for what images cannot show well (gripper closing fully on nothing, stopping, force spikes).
2. With references: compare "now" with the nearest NORMAL and nearest FAILURE references. They are retrieved for
   similarity, so they often look alike overall: find the specific detail that separates the failure from the
   normal ones and check that detail in the query. Use the other-failure-type examples to know what failures of
   this task look like. Do not simply copy the label of the most similar reference.
3. With retrieval statistics: treat them as evidence from the robot's memory, not as the answer; weigh them against
   what you see.
4. p_fail = your probability that the robot is failing now or will within about 2 s. Use the full range.

Answer for every case listed, in order, with the case id, p_fail and the most likely cause ("none" if normal).
