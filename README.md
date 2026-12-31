# Teach by Preference

<!-- series -->
*Project 20 of 20 in my NLP from scratch series. Previous: [Choosing the Next Word](https://github.com/bhargav0823aus-rgb/choosing-the-next-word)*
<!-- /series -->

How do you teach a language model to write *better*? You cannot give it the right answer, because there is no single right answer. But you can show it two texts and say: **this one, not that one**.

That is how chat assistants learn to be helpful. This project builds one of the simplest ways to do it, **DPO** (direct preference optimisation), from scratch. It teaches a small story-writing model to be more cheerful.

![From one model to a more cheerful one](images/how-it-works.png)

> **The preference here is a simple rule that I wrote, not the opinion of real people.** It counts happy words and subtracts sad ones. That makes it easy to measure, and also easy to fool, as you will see.

## A worked example

The model continues the same beginning four times. The rule scores each version:

| Version | Happy words | Sad words | Score |
|---|---|---|---|
| "They **laughed** and **hugged**. She was **happy**." | 3 | 0 | **+3** |
| "They went to the park." | 0 | 0 | 0 |
| "She **smiled**, but he was **sad**." | 1 | 1 | 0 |
| "He **cried** because he was **sad** and **alone**." | 0 | 3 | **−3** |

The best and the worst become a pair. If all four are about equally cheerful, there is nothing to learn, so the story is skipped. In real systems, people (or another model) make this choice.

## How DPO works

A frozen copy of the starting model, the **reference**, keeps watch. For every text, ask: *how much more likely has it become than it was under the reference?* Call that the **gain**. DPO wants the better text to gain more than the worse one:

```python
margin = (better - better_ref) - (worse - worse_ref)
return -logsigmoid(beta * margin).mean()
```

This is the whole method, in [dpo.py](src/preference/dpo.py). Each value is the log of a text's chance.

**An example by hand.** The better text went from −11.0 to −10.0, a gain of 1.0. The worse one went from −11.5 to −12.0, a gain of −0.5. The margin is 1.5. With beta = 0.5, the loss is −log(sigmoid(0.75)) = 0.39. Before any training, the margin is 0 and the loss is log 2 = 0.69.

**What does beta do?** It sets the length of the leash. A large beta is satisfied by a small margin, so the model stays close to where it started. A small beta keeps pulling.

**Why is it so popular?** The older method first trains a second model to predict what people like, and then lets the first one chase its praise with reinforcement learning. DPO needs neither. It reads the preference directly from how much each text has gained.

## What changed

I made 3,582 pairs and trained the model on them with four different values of beta. Then every version continued the beginnings of 400 stories that it had never seen.

![Results](results/scores.png)

| | Before | Beta 5 | Beta 0.5 | Beta 0.1 | Beta 0.02 |
|---|---|---|---|---|---|
| **Cheerfulness** (happy words − sad words) | 1.00 | 3.87 | 5.07 | 6.81 | 0.14 |
| Stories with a sad word | 36% | 6% | 2% | 1% | 0% |
| Happy words that are *not* on my list | 0.57 | 0.69 | 0.81 | 1.01 | 0.01 |
| How odd the text looks to the old model (perplexity) | 4.8 | 5.1 | 5.2 | 6.8 | 13,890 |
| Variety across stories | 90% | 87% | 83% | 80% | 2% |
| Repeats itself within a story | 1% | 1% | 1% | 1% | 97% |

*Perplexity: the lower, the more normal the text looks to the starting model. Variety: of all four-piece groups in the stories, how many are different? The dots in the left chart use the first 200 of the 400 stories.*

**It works, up to a point.** With beta = 0.5, 93% of the stories became more cheerful, and the text looks almost as natural as before (5.2 against 4.8). With beta = 0.1 the score is higher still, but sense starts to suffer. Here is one beginning, continued by each version: *"Once there was a playful little girl. She liked to go outside and play. She would run around in the green grass..."*

| Version | What it wrote |
|---|---|
| Before | "...and have a lot of fun. One day she noticed a spark in the sky. [...] She was scared that the spark came away and she was very scared." |
| Beta 0.5 | "...and laugh as she ran. [...] One day she brought her favourite toy [...]. She was very happy and loved it!" |
| Beta 0.1 | "...and laugh as she laughed and ran around. [...] She asked her friends, 'What kind of beautiful leaf you sing?' [...] Everyone cheered and hugged her." |
| Beta 0.02 | "...and and and and and and and and and and and and" |

### Why did the last one collapse?

DPO never asks for the better text to become *more* likely. It only asks for a gap. This is what happened to the pairs it was trained on:

| | Beta 5 | Beta 0.5 | Beta 0.1 | Beta 0.02 |
|---|---|---|---|---|
| Gain of the better texts | −1.1 | −8.1 | −61.1 | −805.5 |
| Gain of the worse texts | −14.8 | −34.2 | −149.3 | −1,295.7 |

In every run, **both** texts became less likely, and the worse one more so. With a large beta, a small gap is enough, so little harm is done. With beta = 0.02, only an enormous gap will do, and the model got there by destroying both texts. The loss calls this a complete success: the average gap is 490, and at that gap the loss is only 0.00006. The stories say *and and and*.

**So look at the text, and never only at the loss.**

### Did it learn the idea, or only my list?

I kept a second list of 24 happy words that the rule does not know, such as *amazing*, *lucky* and *delicious*. The model was never rewarded for them. With beta = 0.5, its stories contain 40% more of these words, while the score for the words on my list went up fivefold. So it mostly learned the list, and a little of the idea behind it.

That is the danger with any reward. A model learns what you measure, not what you meant.

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 44 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                  # needs no data
python download.py                # 19 MB
python -m preference.base         # trains the story writer, 8 minutes on a laptop GPU
python -m preference.train        # makes the pairs and trains four times, 7 minutes
python -m preference.plots
```

## Limits

- **My rule is not taste.** It knows 30 happy and 29 sad words. A story can be full of happy words and still be bad.
- **The model is small.** It has 12 million numbers and learned from 21,000 short stories, so many of its stories make little sense, before and after.
- **One random seed**, and the same learning rate for every beta.
- **The score is the rule it was trained on.** That shows that DPO works, not that the stories are better. Nobody has read and compared all of them.

## Credits

- Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (2023)
- Christiano et al., *Deep Reinforcement Learning from Human Preferences* (2017), and Ouyang et al., *Training Language Models to Follow Instructions with Human Feedback* (2022), for the approach that DPO simplifies
- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), Eldan and Li (2023), CDLA-Sharing 1.0

<!-- series -->
## The whole series

<details>
<summary>All 20 projects</summary>

**Text basics**

1. [Cleaning Messy Text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text): tokeniser, sentence splitter, stemmer
2. [Three Ways to Split Words](https://github.com/bhargav0823aus-rgb/three-ways-to-split-words): BPE, WordPiece, Unigram
3. [Build a Search Engine](https://github.com/bhargav0823aus-rgb/build-a-search-engine): inverted index, TF-IDF, BM25
4. [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling): edit distance, noisy channel
5. [Predict the Next Word](https://github.com/bhargav0823aus-rgb/predict-the-next-word): n-grams, Kneser-Ney

**Classic machine learning**

6. [Is This Spam?](https://github.com/bhargav0823aus-rgb/is-this-spam): Naive Bayes
7. [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review): logistic regression
8. [Name That Word Type](https://github.com/bhargav0823aus-rgb/name-that-word-type): hidden Markov model, Viterbi
9. [Find the Names](https://github.com/bhargav0823aus-rgb/find-the-names): conditional random field
10. [How Sentences Fit Together](https://github.com/bhargav0823aus-rgb/how-sentences-fit-together): dependency parser
11. [What Is This About?](https://github.com/bhargav0823aus-rgb/what-is-this-about): LDA topic model
12. [The Short Version](https://github.com/bhargav0823aus-rgb/the-short-version): TextRank, ROUGE

**Neural networks**

13. [Tiny Autograd](https://github.com/bhargav0823aus-rgb/tiny-autograd): automatic differentiation
14. [Networks With Memory](https://github.com/bhargav0823aus-rgb/networks-with-memory): RNN, GRU, LSTM
15. [Reading With Filters](https://github.com/bhargav0823aus-rgb/reading-with-filters): convolutional network
16. [Translate With Attention](https://github.com/bhargav0823aus-rgb/translate-with-attention): seq2seq with attention, BLEU

**Modern language models**

17. [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature): masked language model
18. [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less): LoRA
19. [Choosing the Next Word](https://github.com/bhargav0823aus-rgb/choosing-the-next-word): beam search, top-p, speculative decoding
20. **Teach by Preference**: DPO (you are here)

</details>
<!-- /series -->
