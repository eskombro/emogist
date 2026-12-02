# Step 12: emoji decoder experiment

Can a small model, trained to read the emojis back into a sentence, read them as well as Claude Haiku, the large model that decodes them in every score of this project?

**Status:** ✅ done. Dev set only.

# Question

Every score since step 1 is a round trip: Claude Haiku reads the emojis back into a sentence, and a judge compares that guess with the original. This step trains Qwen3.5 2B, the same small model as the v2 emoji model, to do Haiku's part. It then asks two questions:

1. Does training help? Compare with the same model untrained, given the same instruction.
2. Does it get as close as Haiku? Compare on the same emojis, with the same judge.

The trained decoder does **not** replace Haiku in the scorer. Haiku stands in for a person who sees the emojis for the first time. A decoder trained on the teacher's labels has learned the teacher's habits, so as a scorer it would rate the model too kindly. In step 9, Flash rating its own labels showed this effect: 0.37 → 0.73 by its own reading, against 0.57 → 0.58 by Claude's.

# Plan

## Decisions

| Decision | Choice | Who / where |
|---|---|---|
| Data | Step 9's `train_main.jsonl` (6,000 rows, EN+FR+ES), the same rows as the v2 model with the columns swapped: emojis in, sentence out. Every row is used, with no new selection. The labels are by DeepSeek V4.1 Flash, whose terms allow training on them. Claude's decodes (`cache/decode_cache.csv`) are **not** used, because Anthropic's terms don't allow it | Project rules |
| Model | A new LoRA on the original Qwen3.5 2B | Author |
| Instruction | "These emojis summarise an everyday sentence. Write that sentence in {language}. Answer with the sentence only." The language goes in the instruction, because emojis don't say which language to answer in | Proposed by Claude, kept by the author |
| Training settings | Same as step 10: 3 epochs, batch 4 × 2, learning rate 0.0002, rank 16, the same 10% validation split (seed 42), keeping the epoch with the lowest validation loss | Step 10 recipe |
| Test set | Untouched | Project rule |

## Method

**Input:** the emojis the v2 model wrote for the 300 dev sentences (`10_v2_fine_tuning/runs/run_qwen2b_v2_main/dev_outputs_qwen2b_v2_main.csv`). The readers see the model's emojis, not the teacher's. Only the 295 valid outputs count, because an invalid emoji output isn't the reader's fault.

**Readers**, each compared with the original sentence by the v2.1 judge (step 7):

| Reader | Source |
|---|---|
| Trained decoder | This step's adapter, in Colab (16-bit) |
| Untrained Qwen3.5 2B | The same notebook with the adapter switched off, given the same instruction |
| Claude Haiku | The scorer's decoder (v1 decoder prompt), already judged in step 10, so it adds no cost |

Comparisons are paired on the same emojis, with 95% bootstrap intervals.

# Results

## Training

5,400 training and 600 validation examples, 3 epochs on a T4. The validation loss by epoch was 0.859, **0.843** and 0.877, so epoch 2 was kept, as in step 10 (0.838 there). No reading is empty or longer than one line. The trained decoder's sentences average 11.6 words, like the originals (11.7) and Haiku's (12.2). The untrained model writes shorter ones (9.3 words), which mostly describe the pictures instead of guessing a sentence.

## Scores

Score on the 295 valid dev outputs (0–1, v2.1 judge), with 95% intervals:

| Reader | All | English | French | Spanish | Real | AI |
|---|---|---|---|---|---|---|
| **Trained decoder** | **0.48** [0.45, 0.52] | 0.52 | 0.46 | 0.47 | 0.43 | 0.54 |
| Untrained Qwen | 0.29 [0.26, 0.32] | 0.32 | 0.29 | 0.24 | 0.30 | 0.27 |
| Claude Haiku | 0.48 [0.44, 0.52] | 0.46 | 0.47 | 0.51 | 0.47 | 0.49 |

Paired differences on the same emojis:

| | All | English | French | Spanish | Real | AI |
|---|---|---|---|---|---|---|
| Trained − untrained | **+0.20** [+0.16, +0.24] | +0.19 | +0.17 | +0.23 | +0.12 | +0.27 |
| Trained − Haiku | **+0.00** [−0.04, +0.04] | +0.05 | −0.01 | −0.03 | −0.04 | +0.05 |

Training added 0.20, clearly, in every language. The trained 2B decoder then **ties Haiku**. It does better on 96 sentences, worse on 96 and the same on 103. No language or source difference against Haiku is significant.

The trained decoder got full marks on 50 readings (Haiku 54, untrained 12) and zero on 31 (Haiku 29, untrained 86). None of its readings repeats the original sentence word for word.

Mean criteria points (of 2), trained vs untrained: topic 1.27 vs 0.83, event 0.81 vs 0.43, outcome 0.71 vs 0.32.

By type, with 15 to 45 sentences each, so the differences are indicative only:

| Type | Trained | Untrained | Haiku |
|---|---|---|---|
| conditional | 0.59 | 0.27 | 0.52 |
| mishap | 0.64 | 0.32 | 0.56 |
| numbers | 0.61 | 0.27 | 0.58 |
| moment | 0.55 | 0.29 | 0.49 |
| past | 0.53 | 0.29 | 0.48 |
| future | 0.51 | 0.37 | 0.47 |
| other | 0.48 | 0.30 | 0.45 |
| speech | 0.44 | 0.20 | 0.50 |
| question | 0.42 | 0.22 | 0.44 |
| long | 0.36 | 0.33 | 0.49 |

## Where they differ

The two readers tie on average but fail in different places.

**The trained decoder knows the v2 signs.** Haiku's decoder prompt has the v1 legend, which doesn't explain 🙋 (I, me) or ⏳ (a length of time). Haiku often reads 🙋 as someone raising a hand:

| Emojis | Original | Trained decoder | Haiku |
|---|---|---|---|
| 🙋🏠⏳❌ | I'm not going to stay here much longer. | I'm not staying here long. | I raised my hand to ask, but the house was quiet and there was no time left. |
| 👨‍💼🏢 ⏳1️⃣2️⃣ | My friend has worked at this office for 12 years. | My boss has been here for 12 years. | The businessman is at the office at 12 o'clock. |
| 🙋🪑🎉 ❓ | Do I really have to sit through this whole reunion? | Do I really have to sit through this whole party alone? | Someone raised their hand to ask if the chair was free for the party. |

**Haiku reads plain pictures better.** The trained decoder sometimes forces a pattern from its training labels, for example reading ➡️ as an "if … then" sentence, or it misses the everyday meaning:

| Emojis | Original | Trained decoder | Haiku |
|---|---|---|---|
| 🍽️✅ ➡️ 🍔❌ 😌 | I already ate dinner, so I'm not hungry now. | If we get the table reserved, we won't have to worry about the restaurant running out of food. | I finished my dinner, so I didn't need a burger, and I felt relaxed. |
| 🙋🚽 ❓ | May I use your bathroom? | Why am I in the toilet? | Someone raised their hand and asked where the bathroom is? |

This matches the scores by type: the trained decoder leads on conditionals, numbers and AI-written sentences, which are the cases closest to its training labels. Haiku leads on long sentences, speech and real Tatoeba sentences.

# Decision

The trained 2B decoder reads the v2 emojis as well as Claude Haiku (0.48 vs 0.48, difference +0.00 [−0.04, +0.04]), and training made it a much better reader than the untrained model (+0.20). It stays an experiment: Haiku remains the scorer's decoder. The adapter is kept for a possible guessing game, where it could play against the player.

# Lessons and limitations

- **Most of the loss is in the emojis, not the reader.** Two very different readers, a 2B model and Claude Haiku, land on the same score. A 6-emoji summary of a 12-word sentence drops details that no reader can recover, such as who exactly, when, or why.
- **Equal averages hide different strengths.** The trained decoder knows the project's signs; Haiku knows the world. A reader that combined both would probably score higher than either.
- **The scorer's legend is behind the model.** Haiku's v1 legend doesn't explain the v2 signs, and some of its errors come from that. It was kept unchanged so that v1 and v2 scores stay comparable, but it makes Haiku a stricter reader of v2 emojis than someone who knows the signs.
- **A decoder trained on the teacher's labels is not a neutral judge.** Its high marks on conditionals and AI sentences come partly from sharing the teacher's habits. That's why it was never used as the scorer.
- **Dev set only:** the test set was not used, and these figures come from the same 300 dev sentences as steps 7 to 11.

# Cost

589 Sonnet judgements of the two Qwen readings, about $2. Haiku's readings were judged in step 10, so they added no cost. Training used a free Colab T4.

# Files

| Path | Purpose |
|---|---|
| `train_decoder.ipynb` | Colab notebook: train, read the dev emojis with and without the adapter, download a zip |
| `score_dev.py` | Counts missing judgements (no API calls), or with `--run` judges and prints the comparisons |
| `runs/run_qwen2b_decoder/` | Dev readings, settings and loss history (the adapter and the zip are not committed) |
| `results/dev_scores_decoder.csv` | Per-sentence readings and criteria scores for the three readers |

**Scorer check:** with Haiku's step 10 readings standing in for both Qwen readers, `score_dev.py` reproduced Haiku's 0.48 from the cache with no API calls, and every difference was +0.00.

# Reproduce

1. Open `train_decoder.ipynb` in Colab with a **T4 GPU**. Upload `09_v2_dataset_and_labels/train_main.jsonl` and `10_v2_fine_tuning/runs/run_qwen2b_v2_main/dev_outputs_qwen2b_v2_main.csv`, run the cells in order, and run step 7 **once**.
2. Unzip the downloaded archive into `runs/run_qwen2b_decoder/`.
3. Then:

```bash
python 12_decoder/score_dev.py          # what is missing, no API calls
python 12_decoder/score_dev.py --run    # judge, then report
```
