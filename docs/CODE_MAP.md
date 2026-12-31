# Code map: Language Model Alignment Using DPO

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

The model has only four kinds of parts: a table with numbers for each piece, blocks with attention and a feed-forward part, a normalisation step, and the same table again at the end to turn numbers back into scores.

The cache is a dictionary for each block. If one is passed in, the block adds the new keys and values to it and uses the old ones, so the earlier text does not have to be read again.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class Norm`](../src/preference/model.py#L12) | Rescales each piece's numbers to a steady size | Keeps a deep network stable | `Block.__init__`, `GPT.__init__` |
| [`.__init__()`](../src/preference/model.py#L13) | Creates a learnable scale<br>*Takes* `size` | The model can adjust the effect | runs when you create one |
| [`.forward()`](../src/preference/model.py#L17) | Divides each piece's numbers by their typical size, then applies the scale<br>*Takes* `x` | Runs before attention and before the feed-forward part, so neither sees numbers that are too large | runs when you call the object, as in `x(...)` |
| [`turn()`](../src/preference/model.py#L21) | Rotates the numbers by an angle that depends on the position<br>*Takes* `x`, `start` | Tells attention how far apart two pieces are | `Block.forward` |
| [`class Block`](../src/preference/model.py#L29) | Attention, then a feed-forward part, each with a shortcut | The unit that is stacked to build the model | `GPT.__init__` |
| [`.__init__()`](../src/preference/model.py#L30) | Creates the tables for attention and for the feed-forward part<br>*Takes* `size`, `heads`, `drop` | One big table holds queries, keys and values, which is faster than three | runs when you create one |
| [`.forward()`](../src/preference/model.py#L36) | Runs both parts, using the cache if there is one<br>*Takes* `x`, `cache=None` | Each piece can only see earlier ones | runs when you call the object, as in `x(...)` |
| [`class GPT`](../src/preference/model.py#L52) | The whole model: a word table, a stack of blocks and a score for every piece | Gives a score to every possible next piece | `load_base` in train.py, `main` in base.py |
| [`.__init__()`](../src/preference/model.py#L53) | Stacks the blocks and creates the word table<br>*Takes* `vocab`, `size=384`, `layers=6`, `heads=6`, `longest=256`, `drop=0.0` | The word table is used at both ends | runs when you create one |
| [`.forward()`](../src/preference/model.py#L62) | Turns piece numbers into scores<br>*Takes* `ids`, `caches=None` | Used for training and for writing | runs when you call the object, as in `x(...)` |
| [`.new_caches()`](../src/preference/model.py#L68) | Makes an empty cache for each block | Lets writing skip work that is already done | `write` in pairs.py |

## tokenizer.py

Splits text into word pieces with byte-pair encoding.

It works on bytes and not on letters. Every text consists of the same 256 byte values, so no character can ever be unknown, not even an emoji. The first 256 numbers stand for the bytes, and each merge adds one more.

Spaces belong to the word that follows them. That is why the pieces can be joined again without guessing where the spaces were.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class BPETokenizer`](../src/preference/tokenizer.py#L10) | Holds the learned merges and the vocabulary | Works on bytes, so any text can be encoded | `tokenizer` in base.py |
| [`.__init__()`](../src/preference/tokenizer.py#L11) | Builds the vocabulary from a list of merges<br>*Takes* `merges=()` | The merges are all that needs saving | runs when you create one |
| [`.__len__()`](../src/preference/tokenizer.py#L19) | Says how many pieces there are | The model needs to know this | runs for `len(x)` |
| [`.train()`](../src/preference/tokenizer.py#L23) | Joins the most common pair again and again<br>*Takes* `text`, `vocab_size` | Learns useful pieces from the training text | `tokenizer` in base.py |
| [`._encode_piece()`](../src/preference/tokenizer.py#L52) | Splits one word and remembers the result<br>*Takes* `piece` | Common words are only worked out once | `.encode()` |
| [`.encode()`](../src/preference/tokenizer.py#L63) | Turns text into piece numbers<br>*Takes* `text` | The way into the model | `as_ids` in base.py, `beginnings` in train.py |
| [`.decode()`](../src/preference/tokenizer.py#L66) | Turns piece numbers back into readable text<br>*Takes* `ids` | The model answers in numbers, and people need words | `make_pairs` in pairs.py, `judge` in train.py, `main` in train.py |
| [`.save()`](../src/preference/tokenizer.py#L69) | Writes the merges to a file<br>*Takes* `path` | So that training is only needed once | `tokenizer` in base.py |
| [`.load()`](../src/preference/tokenizer.py#L74) | Reads the saved merges and rebuilds the tokenizer<br>*Takes* `path` | Gives exactly the same splits every time, with no new training | `tokenizer` in base.py |
| [`_merge()`](../src/preference/tokenizer.py#L79) | Joins one pair wherever it appears<br>*Takes* `ids`, `pair`, `new_id` | Used for training and for encoding | `BPETokenizer._encode_piece`, `BPETokenizer.train` |

## base.py

Trains the starting model, which writes short children's stories.

This part has nothing to do with preferences. It trains an ordinary small language model on children's stories, so that there is something to improve.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`stories()`](../src/preference/base.py#L19) | Reads the stories and keeps 5% aside | The tests need stories that the model has not seen | `main`, `main` in train.py |
| [`tokenizer()`](../src/preference/base.py#L27) | Loads the tokenizer, or trains it the first time<br>*Takes* `texts`, `size=4000`, `path` | Training takes a while, so it is done once | `main`, `main` in train.py |
| [`as_ids()`](../src/preference/base.py#L34) | Joins all stories into one long row of numbers<br>*Takes* `tok`, `texts` | Training cuts random parts out of it | `main` |
| [`test_loss()`](../src/preference/base.py#L40) | Measures the loss on unseen stories<br>*Takes* `model`, `ids`, `device` | Shows how good the model is | `main` |
| [`main()`](../src/preference/base.py#L50) | Trains the starting model on short stories and saves it | Run this first: DPO needs a model that can already write | you, from the command line |

## rule.py

The preference: a simple rule, not the opinion of real people.

The lists are written by hand and were fixed before the training. `NOT_ON_THE_LIST` is never used for rewards. It exists only to find out later whether the model has learned more than the list.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`words_in()`](../src/preference/rule.py#L18) | Lists the different words of a text in lower case<br>*Takes* `text` | "Happy happy happy" should count only once | `cheerfulness`, `judge` in train.py, `other_happy_words` |
| [`cheerfulness()`](../src/preference/rule.py#L22) | Counts different happy words and subtracts sad ones<br>*Takes* `text` | Decides which of two stories is better | `judge` in train.py, `main` in train.py, `make_pairs` in pairs.py |
| [`other_happy_words()`](../src/preference/rule.py#L27) | Counts happy words that the rule does not know<br>*Takes* `text` | A test: has the model learned my list, or the idea of being cheerful? | `judge` in train.py |

## pairs.py

Makes the training pairs.

The model makes its own training material. It writes four versions of each story, and the rule picks the best and the worst one. No new text from outside is needed.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`write()`](../src/preference/pairs.py#L8) | Lets a model continue many stories at once<br>*Takes* `model`, `starts`, `n`, `rng`, `top_p=0.95`, `size=256` | Used for making pairs and for testing | `judge` in train.py, `make_pairs` |
| [`make_pairs()`](../src/preference/pairs.py#L27) | Writes four versions of each story and keeps the best and the worst<br>*Takes* `model`, `tok`, `starts`, `n`, `rng`, `versions=4`, `gap=2` | DPO learns from such pairs | `main` in train.py |

## dpo.py

Direct preference optimisation: the heart of this project.

The two functions are all there is to DPO. `log_chance` asks a model how likely it finds a text, and `dpo_loss` compares four such numbers: both texts, under the new model and under the frozen one.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`log_chance()`](../src/preference/dpo.py#L15) | Works out how likely a model finds a continuation<br>*Takes* `model`, `ids`, `start`, `real` | DPO compares these numbers | `chances` in train.py, `teach` in train.py |
| [`dpo_loss()`](../src/preference/dpo.py#L24) | Rewards the better text for gaining more than the worse one<br>*Takes* `better`, `worse`, `better_ref`, `worse_ref`, `beta` | One line of maths replaces a much larger system | `teach` in train.py |

## train.py

Trains with DPO and measures what changed.

`teach` returns a new model and never touches the old one, because the old one is the reference. While it learns, `check` is called five times, and that is where the dots in the chart come from.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`load_base()`](../src/preference/train.py#L20) | Loads the starting model<br>*Takes* `device` | It also serves as the frozen reference | `main` |
| [`beginnings()`](../src/preference/train.py#L27) | Takes the first words of many stories<br>*Takes* `tok`, `texts`, `n`, `device` | The model has to continue them | `main` |
| [`chances()`](../src/preference/train.py#L33) | Works out the log chance of many stories, 64 at a time<br>*Takes* `model`, `ids` | All at once would not fit in memory | `judge`, `main`, `teach` |
| [`groups()`](../src/preference/train.py#L38) | Lists every group of four pieces in a story<br>*Takes* `ids`, `n=4` | The basis of the next two measurements | `repeated`, `variety` |
| [`repeated()`](../src/preference/train.py#L42) | Measures how much a story repeats itself<br>*Takes* `ids` | One of the things that can go wrong: a broken model says the same word forever | `judge` |
| [`variety()`](../src/preference/train.py#L48) | Measures how different the stories are from each other<br>*Takes* `stories_` | Another thing that can go wrong: every story could become the same happy one | `judge` |
| [`judge()`](../src/preference/train.py#L55) | Writes a story for every beginning, and measures cheerfulness, oddness, repetition and variety<br>*Takes* `model`, `base`, `tok`, `starts`, `seed=0` | Looks at the gain and at the damage | `main` |
| [`teach()`](../src/preference/train.py#L66) | Copies the model, then improves the copy pair by pair<br>*Takes* `base`, `better`, `worse`, `beta`, `rounds`, `rate`, `check`, `size=16` and 1 more | The original stays as it was, because it is the reference | `main` |
| [`main()`](../src/preference/train.py#L89) | Trains at four strengths and saves the results | Produces the numbers in the README | you, from the command line |

## plots.py

Draws the results.

The scale at the bottom of the left chart grows by factors of ten. Otherwise the run that collapsed would push all the others into a corner.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../src/preference/plots.py#L14) | Draws the gain against the damage, and the share of happy and sad stories | Produces the picture in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

Each entry in `FILES` holds an address and a size limit in megabytes. A file that is already there is skipped. If a download turns out larger than its limit, the program stops, because then something other than the expected file is arriving.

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
