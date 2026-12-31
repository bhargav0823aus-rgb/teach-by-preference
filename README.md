# Language Model Alignment Using DPO

How do you teach a language model to write *better*? You cannot give it the right answer, because there is no single right answer. But you can show it two texts and say: **this one, not that one**.

That is how chat assistants learn to be helpful. This project builds one of the simplest ways to do it, **DPO** (direct preference optimisation), from scratch. It teaches a small story-writing model to be more cheerful.

![From one model to a more cheerful one](images/how-it-works.png)

> **The preference here is a simple rule that I wrote, not the opinion of real people.** It counts happy words and subtracts sad ones. That makes it easy to measure, and also easy to fool, as you will see.

## Where this is used

A language model that has only read text can continue it. It does not know that it should be polite, answer the question, or refuse to help with something dangerous. This last step is taught with preferences. People see two answers to the same question and choose the better one, many thousands of times.

At first, this was done with a method called RLHF (*reinforcement learning from human feedback*). It made ChatGPT possible, but it is complicated and easily gets out of balance. DPO was published in 2023, and it reaches the same goal with one line of mathematics. Since then, many open models have been trained with it, or with one of its relatives.

### The words used on this page

| Term | Meaning |
|---|---|
| Pair | two texts with the same beginning, of which one is better |
| Reference | the frozen copy of the starting model |
| Gain | how much more likely a text has become, compared with the reference |
| Gap (margin) | the gain of the better text minus the gain of the worse one |
| beta | how strictly the model has to stay close to the reference |

## A worked example

The model continues the same beginning four times. The rule scores each version:

| Version | Happy words | Sad words | Score |
|---|---|---|---|
| "They **laughed** and **hugged**. She was **happy**." | 3 | 0 | **+3** |
| "They went to the park." | 0 | 0 | 0 |
| "She **smiled**, but he was **sad**." | 1 | 1 | 0 |
| "He **cried** because he was **sad** and **alone**." | 0 | 3 | **−3** |

The best and the worst become a pair. If all four are about equally cheerful, there is nothing to learn, so the story is skipped. In real systems, people (or another model) make this choice.

### How likely is a text?

DPO works with the chance of a whole text. The model writes one piece at a time, so the chance of the text is the product of the chances of its pieces. If three pieces had 0.5, 0.2 and 0.1, the text has 0.5 × 0.2 × 0.1 = 0.01.

With 100 pieces, such a number becomes far too small to handle. So the code adds logarithms: −0.69 − 1.61 − 2.30 = **−4.6**. A text of 100 pieces is often somewhere around −160, and a gain of 1 means that it has become 2.7 times as likely.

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

### How long is the leash?

![How quickly each beta is satisfied](images/leash.png)

The loss starts at 0.69 and falls as the gap between the better and the worse text grows. (The scale at the bottom grows by factors of ten.) Each curve shows how large the gap has to be until the model is left in peace:

| beta | Gap needed for a loss of 0.01 | Gap that was reached on average |
|---|---|---|
| 5 | 0.9 | 13.7 |
| 0.5 | 9.2 | 26.1 |
| 0.1 | 46 | 88.2 |
| 0.02 | 230 | 490.2 |

A gap of 230 means that the better text has become e²³⁰ times as likely as the worse one, compared with the start. No sensible change of style needs that. The only way to get there is to damage the model.

### From one beginning to a finished lesson

1. **Write.** The starting model continues 4,000 story beginnings, four times each ([pairs.py](src/preference/pairs.py)).
2. **Judge.** The rule gives each version a score. The best and the worst become a pair, if they are at least two points apart. 3,582 pairs are left.
3. **Look up the reference.** The frozen model works out how likely it finds each of these texts. It never changes, so this is done once.
4. **Learn.** The copy goes through all pairs twice, 16 at a time, and widens the gap a little with each step ([train.py](src/preference/train.py)).
5. **Test.** Both models continue 400 new beginnings with the same random numbers, so that the stories can be compared one by one.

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

## Questions you might ask

**Why not simply train on the good stories?** That works too, but it only shows the model what to do. With pairs, it also learns what to avoid, and it sees both versions of the *same* story. So it learns what makes the difference, and not only what good stories have in common.

**Where does the frozen copy come in?** Without it, the model could reach any gap it likes and forget how to write. The reference turns the question from "how likely is this text?" into "how much has it changed?".

**Which beta should you use?** Common values in published work are between 0.1 and 0.5. In this test, 0.5 was a good balance. The best value depends on the model, the length of the texts and the size of the steps, so it has to be tried out.

**What does this say about chatbots?** Their preferences come from people, but the principle is the same, and so is the risk. If people tend to prefer long or flattering answers, the model learns to be long and flattering.

**What would come next?** Real preferences from real readers, and a model that is large enough to tell a sensible story in the first place.

## Limits

- **My rule is not taste.** It knows 30 happy and 29 sad words. A story can be full of happy words and still be bad.
- **The model is small.** It has 12 million numbers and learned from 21,000 short stories, so many of its stories make little sense, before and after.
- **One random seed**, and the same learning rate for every beta.
- **The score is the rule it was trained on.** That shows that DPO works, not that the stories are better. Nobody has read and compared all of them.

## Credits

- Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (2023)
- Christiano et al., *Deep Reinforcement Learning from Human Preferences* (2017), and Ouyang et al., *Training Language Models to Follow Instructions with Human Feedback* (2022), for the approach that DPO simplifies
- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), Eldan and Li (2023), CDLA-Sharing 1.0
