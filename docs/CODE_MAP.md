# Code map: Teach by Preference

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [model.py](../src/preference/model.py) | A small GPT that writes one piece at a time. | nothing else here |
| [tokenizer.py](../src/preference/tokenizer.py) | Splits text into word pieces with byte-pair encoding. | nothing else here |
| [base.py](../src/preference/base.py) | Trains the starting model, which writes short children's stories. | [model.py](#modelpy), [tokenizer.py](#tokenizerpy) |
| [rule.py](../src/preference/rule.py) | The preference: a simple rule, not the opinion of real people. | nothing else here |
| [pairs.py](../src/preference/pairs.py) | Makes the training pairs. | [rule.py](#rulepy) |
| [dpo.py](../src/preference/dpo.py) | Direct preference optimisation: the heart of this project. | nothing else here |
| [train.py](../src/preference/train.py) | Trains with DPO and measures what changed. | [base.py](#basepy), [dpo.py](#dpopy), [model.py](#modelpy), [pairs.py](#pairspy), [rule.py](#rulepy) |
| [plots.py](../src/preference/plots.py) | Draws the results. | nothing else here |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## model.py

A small GPT that writes one piece at a time.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class Norm`](../src/preference/model.py#L12) | Rescales each piece's numbers to a steady size | Keeps a deep network stable | `Block.__init__`, `GPT.__init__` |
| [`.__init__()`](../src/preference/model.py#L13) | Creates a learnable scale | The model can adjust the effect | runs when you create one |
| [`.forward()`](../src/preference/model.py#L17) | Divides each piece's numbers by their typical size, then applies the scale | Runs before attention and before the feed-forward part, so neither sees numbers that are too large | runs when you call the object, as in `x(...)` |
| [`turn()`](../src/preference/model.py#L21) | Rotates the numbers by an angle that depends on the position | Tells attention how far apart two pieces are | `Block.forward` |
| [`class Block`](../src/preference/model.py#L29) | Attention, then a feed-forward part, each with a shortcut | The unit that is stacked to build the model | `GPT.__init__` |
| [`.__init__()`](../src/preference/model.py#L30) | Creates the tables for attention and for the feed-forward part | One big table holds queries, keys and values, which is faster than three | runs when you create one |
| [`.forward()`](../src/preference/model.py#L36) | Runs both parts, using the cache if there is one | Each piece can only see earlier ones | runs when you call the object, as in `x(...)` |
| [`class GPT`](../src/preference/model.py#L52) | The whole model: a word table, a stack of blocks and a score for every piece | Gives a score to every possible next piece | `load_base` in train.py, `main` in base.py |
| [`.__init__()`](../src/preference/model.py#L53) | Stacks the blocks and creates the word table | The word table is used at both ends | runs when you create one |
| [`.forward()`](../src/preference/model.py#L62) | Turns piece numbers into scores | Used for training and for writing | runs when you call the object, as in `x(...)` |
| [`.new_caches()`](../src/preference/model.py#L68) | Makes an empty cache for each block | Lets writing skip work that is already done | `write` in pairs.py |

## tokenizer.py

Splits text into word pieces with byte-pair encoding.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class BPETokenizer`](../src/preference/tokenizer.py#L10) | Holds the learned merges and the vocabulary | Works on bytes, so any text can be encoded | `tokenizer` in base.py |
| [`.__init__()`](../src/preference/tokenizer.py#L11) | Builds the vocabulary from a list of merges | The merges are all that needs saving | runs when you create one |
| [`.__len__()`](../src/preference/tokenizer.py#L19) | Says how many pieces there are | The model needs to know this | runs for `len(x)` |
| [`.train()`](../src/preference/tokenizer.py#L23) | Joins the most common pair again and again | Learns useful pieces from the training text | `tokenizer` in base.py |
| [`._encode_piece()`](../src/preference/tokenizer.py#L52) | Splits one word and remembers the result | Common words are only worked out once | `.encode()` |
| [`.encode()`](../src/preference/tokenizer.py#L63) | Turns text into piece numbers | The way into the model | `as_ids` in base.py, `beginnings` in train.py |
| [`.decode()`](../src/preference/tokenizer.py#L66) | Turns piece numbers back into readable text | The model answers in numbers, and people need words | `make_pairs` in pairs.py, `judge` in train.py, `main` in train.py |
| [`.save()`](../src/preference/tokenizer.py#L69) | Writes the merges to a file | So that training is only needed once | `tokenizer` in base.py |
| [`.load()`](../src/preference/tokenizer.py#L74) | Reads the saved merges and rebuilds the tokenizer | Gives exactly the same splits every time, with no new training | `tokenizer` in base.py |
| [`_merge()`](../src/preference/tokenizer.py#L79) | Joins one pair wherever it appears | Used for training and for encoding | `BPETokenizer._encode_piece`, `BPETokenizer.train` |

## base.py

Trains the starting model, which writes short children's stories.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`stories()`](../src/preference/base.py#L19) | Reads the stories and keeps 5% aside | The tests need stories that the model has not seen | `main`, `main` in train.py |
| [`tokenizer()`](../src/preference/base.py#L27) | Loads the tokenizer, or trains it the first time | Training takes a while, so it is done once | `main`, `main` in train.py |
| [`as_ids()`](../src/preference/base.py#L34) | Joins all stories into one long row of numbers | Training cuts random parts out of it | `main` |
| [`test_loss()`](../src/preference/base.py#L40) | Measures the loss on unseen stories | Shows how good the model is | `main` |
| [`main()`](../src/preference/base.py#L50) | Trains the starting model on short stories and saves it | Run this first: DPO needs a model that can already write | you, from the command line |

## rule.py

The preference: a simple rule, not the opinion of real people.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`words_in()`](../src/preference/rule.py#L18) | Lists the different words of a text in lower case | "Happy happy happy" should count only once | `cheerfulness`, `judge` in train.py, `other_happy_words` |
| [`cheerfulness()`](../src/preference/rule.py#L22) | Counts different happy words and subtracts sad ones | Decides which of two stories is better | `judge` in train.py, `main` in train.py, `make_pairs` in pairs.py |
| [`other_happy_words()`](../src/preference/rule.py#L27) | Counts happy words that the rule does not know | A test: has the model learned my list, or the idea of being cheerful? | `judge` in train.py |

## pairs.py

Makes the training pairs.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`write()`](../src/preference/pairs.py#L8) | Lets a model continue many stories at once | Used for making pairs and for testing | `judge` in train.py, `make_pairs` |
| [`make_pairs()`](../src/preference/pairs.py#L27) | Writes four versions of each story and keeps the best and the worst | DPO learns from such pairs | `main` in train.py |

## dpo.py

Direct preference optimisation: the heart of this project.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`log_chance()`](../src/preference/dpo.py#L15) | Works out how likely a model finds a continuation | DPO compares these numbers | `chances` in train.py, `teach` in train.py |
| [`dpo_loss()`](../src/preference/dpo.py#L24) | Rewards the better text for gaining more than the worse one | One line of maths replaces a much larger system | `teach` in train.py |

## train.py

Trains with DPO and measures what changed.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`load_base()`](../src/preference/train.py#L20) | Loads the starting model | It also serves as the frozen reference | `main` |
| [`beginnings()`](../src/preference/train.py#L27) | Takes the first words of many stories | The model has to continue them | `main` |
| [`chances()`](../src/preference/train.py#L33) | Works out the log chance of many stories, 64 at a time | All at once would not fit in memory | `judge`, `main`, `teach` |
| [`groups()`](../src/preference/train.py#L38) | Lists every group of four pieces in a story | The basis of the next two measurements | `repeated`, `variety` |
| [`repeated()`](../src/preference/train.py#L42) | Measures how much a story repeats itself | One of the things that can go wrong: a broken model says the same word forever | `judge` |
| [`variety()`](../src/preference/train.py#L48) | Measures how different the stories are from each other | Another thing that can go wrong: every story could become the same happy one | `judge` |
| [`judge()`](../src/preference/train.py#L55) | Writes a story for every beginning, and measures cheerfulness, oddness, repetition and variety | Looks at the gain and at the damage | `main` |
| [`teach()`](../src/preference/train.py#L66) | Copies the model, then improves the copy pair by pair | The original stays as it was, because it is the reference | `main` |
| [`main()`](../src/preference/train.py#L89) | Trains at four strengths and saves the results | Produces the numbers in the README | you, from the command line |

## plots.py

Draws the results.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../src/preference/plots.py#L14) | Draws the gain against the damage, and the share of happy and sad stories | Produces the picture in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L12) | Downloads each file once, and stops if a file is larger than expected | The data belongs to others, so it is fetched from them and not stored here | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_preference.py](../tests/test_preference.py)**

- Rule
- Words the rule does not know
- Repetition and variety
- Scoring in batches changes nothing
- Loss by hand
- Before training the loss is log 2
- Log chance counts only the continuation
- Learns a preference and a strict beta moves less
- Pairs put the more cheerful text first
- Writing is repeatable
