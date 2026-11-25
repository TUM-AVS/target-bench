# Target-Bench Leaderboard

The [leaderboard](https://target-bench.github.io/#leaderboard) ranks video world models by the Weighted Overall (WO) score on the 125 Target-Bench evaluation segments, with VGGT-Omega 1B / 512 as the trajectory backbone.

Anyone can submit an entry. You hand in **videos**, not scores. We re-score every entry with the official pipeline on one reference machine, so all numbers on the board come from the same code, weights and hardware.

## How to submit

1. **Generate one video per evaluation segment.** Use the same inputs as the baselines: the current frame and the task description of the segment (`<segment>_current_frame.png` and `<segment>_caption.txt` in `dataset/Benchmark/<segment>/`). Any resolution and frame rate is fine. The evaluator samples 9 frames uniformly over the whole video; the baseline videos are about 8 seconds long.

   Video generation is stochastic. If you can, submit **three independent runs** with different random seeds (three sets of 125 videos). The board then reports the mean over the runs. A single run is accepted too; entries averaged over several runs are marked on the board.
2. **Score it yourself.** Put the videos in `dataset/wm_videos/<your model>/<segment>.mp4` and run

   ```bash
   python evaluation/evaluate.py --models <your model>
   ```

   This is the pipeline we use. Your numbers should be close to ours (see [What we check](#what-we-check)).
3. **Upload the videos** to a public Hugging Face or ModelScope dataset, as a folder or as one tar/zip archive: 125 files named `<segment>.mp4`, exactly like the directories in `dataset/Benchmark/`. With several runs, use one folder or archive per run (`run1/`, `run2/`, `run3/`).
4. **Open an issue** with the [Leaderboard submission form](https://github.com/TUM-AVS/target-bench/issues/new?template=leaderboard_submission.yml).

We reply in the issue with the re-scored numbers and close it once the entry is settled.

## What we check

- The archive matches its checksum and holds one decodable video for each of the 125 segments. We compare each video with the current frame and the ground-truth video of its segment to catch mix-ups and copies.
- We run `evaluation/evaluate.py` with VGGT-Omega on the videos. Ground-truth videos and an existing entry are re-scored in the same run to confirm that the reference setup still reproduces the board.
- The board shows **our** numbers. Small differences to yours are expected: GPU and CUDA versions change the trajectory estimates slightly (see the note below the leaderboard). If the WO scores differ by more than about 0.005 we ask you in the issue before listing the entry.

We verify the score of the submitted videos. The description of how they were produced is yours; it is shown as declared.

## Rules

1. **One video per segment and run.** Each run holds the final video for each segment. Runs differ only in their random seeds; all submitted runs are averaged, so do not leave out the weaker ones.
2. **No ground truth of the evaluation segments at inference.** Their ground-truth trajectories and ground-truth videos must not be used to generate the submitted videos or to choose among candidates. Picking the best seed per segment by its score, for example, is not allowed. If you used Target-Bench scores to choose a checkpoint or hyper-parameters, say so in the method description.
3. **Test-time sampling and selection are allowed** as long as rule 2 holds. Declare how many candidates you generate per segment and how the submitted one is chosen. Such entries are tagged on the board, for example `5-sample consensus`, and the tag links to your description. We may ask for all candidates and the selection script so that we can re-run the selection.
4. **Declare your training data**, in particular whether the model was fine-tuned on the released Target-Bench fine-tuning dataset.
5. **Name what you build on.** If the entry uses another model or a released checkpoint, say which.
6. **Code is welcome but not required.** A link to your paper, code or project page is shown next to the entry.

You can ask us to update or withdraw your entry at any time. We may re-label or remove an entry if its description turns out to be inaccurate.

## Questions

Open a regular issue or a discussion in this repository.
