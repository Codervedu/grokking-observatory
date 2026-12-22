# Grokking Observatory

Watch a tiny neural network memorise its homework, look stuck for thousands of steps, then suddenly understand arithmetic.

**[Play with it in your browser](https://codervedu.github.io/grokking-observatory/)**

![A square of 12,769 sums fills in blue as the network memorises, then floods orange as it learns to answer sums it has never seen. Beside it, a tangle of thread opens into a circle.](docs/grokking.gif)

Every frame is a recording of a real training run. To run the page on your own machine:

```bash
python -m http.server 8000 -d docs    # then open http://localhost:8000
```

Drag the timeline, pick any sum to ask the network for its answer at that moment, and compare six networks that differ by one setting each.

## What you are looking at

The task is addition on a clock with 113 hours, so 100 + 20 = 7. There are only 113 × 113 = 12,769 possible sums. The network practises on 30% of them and is tested on the rest.

- **The square** holds every sum, one cell each. Blue cells are practised sums it gets right. Orange cells are sums it has never seen and still gets right.
- **The thread** joins the 113 numbers where the network has placed them. It starts as a scribble and ends as a circle.

By step 140 the network has memorised its practice sums. At step 4,000 it still gets only 16% of new sums right. By step 6,790 it gets 99% right. This late jump is called **grokking**.

## What we found

**One change is enough to stop it.** All six networks memorised their practice sums within 150 steps. What happened next depended on one setting:

| Network | What changed | 99% of new sums right | New sums right at step 15,000 |
|---|---|---|---|
| Baseline | 30% of sums, weight decay 1 | step 6,790 | 100% |
| More data | 60% of sums | step 410 | 100% |
| A third of the weight decay | weight decay 0.3 | not reached | 24.6%, still climbing |
| No weight decay | weight decay 0 | not reached | 7.4% |
| Less data | 20% of sums | not reached | 4.3% |
| Random answers | answers shuffled, no rule to find | not reached | 1.0% (blind guessing gets 0.9%) |

**The jump is repeatable, but its timing is luck.** With three random seeds, the baseline reached 99% at steps 5,310, 6,790 and 9,550.

**"Stuck" is not stuck.** The circles grow quietly while the test score barely moves. Between steps 500 and 4,000 of the baseline run, the share of the number vectors taken up by its four final circles doubles from 12% to 24%. Accuracy on new sums only goes from 7% to 16%.

**The network really does use the circles.** Out of 56 possible circles, the baseline settles on four. We edited the finished network's number vectors and tested it again on the new sums:

| Edit | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Keep only its key circles (4, 5 and 4 of them) | 99.8% | 99.9% | 100% |
| Remove only its key circles | 1.0% | 1.9% | 1.0% |
| Remove the same number of other circles (average of 20 random picks) | 100% | 100% | 100% |

## How it works

**1. The network is small enough to read.** [`grok/model.py`](grok/model.py) is a one-layer transformer written out in full, with no layer library. It turns `a`, `b` and `=` into vectors, mixes them with attention, passes the result through one hidden layer, and scores the 113 possible answers.

**2. It memorises first because that is the quick fix.** A network this size can store every practice answer. Training accuracy hits 100% and there seems to be nothing left to learn.

**3. Weight decay keeps the pressure on.** Every step shrinks all the weights slightly. Memorised answers need large weights, and a general rule needs much less, so the rule slowly wins. In the baseline run the overall weight size peaks near 60 during memorising and ends at 30.

**4. The rule it finds is a circle.** Put the numbers around a circle and adding numbers becomes adding angles, which wraps around by itself. A Fourier transform of the network's number vectors shows which circles it uses. Nobody told it to do this.

**5. We check by surgery.** Finding circles does not prove the network needs them. So [`grok/analyse.py`](grok/analyse.py) removes them from the finished network and measures what breaks.

## Train it yourself

Everything runs on a CPU. One run took 14 to 45 minutes, depending on the recipe, on one core of a 2.1 GHz Xeon.

```bash
pip install -r requirements.txt
python -m grok.train baseline                  # writes runs/baseline-seed0
python -m grok.analyse runs/baseline-seed0     # which circles, and does it need them?
python -m grok.export runs/baseline-seed0 --out docs/data   # play it back on the page
```

The export command rebuilds the page's list of runs from the folders you give it. To bring back the full gallery, train every recipe and pass `runs/*-seed0`, or run `git checkout docs/data`.

Recipes live in [`grok/recipes.py`](grok/recipes.py). Each changes one setting, and adding your own takes one line.

| Folder | What is inside |
|---|---|
| `grok/` | Data, model, training, analysis and export (Python) |
| `web/` | Source of the page (TypeScript, no framework) |
| `docs/` | The built page and its recordings, ready for GitHub Pages |
| `tests/` | Tests, including one that checks the model against textbook attention |
| `tools/` | Records the animation at the top |

To change the page: `cd web && npm install && npm run dev`. To run the tests: `python -m pytest` and `cd web && npm test`.

## Try this next

1. **Find the tipping point.** The network groks with 30% of the sums, and had not with 20% after 15,000 steps. Add recipes in between, or train the 20% one for longer. Its first circle was already forming when we stopped.
2. **Change the rule.** Swap `a + b` for `a - b` or `a * b` in `grok/data.py`. Does it still use circles? Multiplication has a surprise in store.
3. **Predict the jump.** Use only the circles, never the test accuracy, to guess the step at which a run will grok. `frequency_shares` is a good place to start.

## Limits

- This is one small network on one toy task. It shows that grokking happens here, and says little about when large models learn.
- The gallery shows one random seed per setting. Only the baseline was repeated, with three seeds. "Did not learn" means within 15,000 steps, not never.
- The timeline uses a square-root scale, so the first steps look stretched.
- The circles shown are picked by looking at the end of each run, then followed back in time.
- The surgery edits only the number vectors, not the rest of the network.
- Exact numbers can shift slightly with a different PyTorch version or processor. These came from PyTorch 2.15 on CPU.

## Credit

Grokking was first reported by [Power et al. (2022)](https://arxiv.org/abs/2201.02177). The network design, the settings and the Fourier explanation follow [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217). This is an independent reimplementation for learning, not new research.

Code: [MIT](LICENSE). Typeface: [Alegreya Sans](docs/fonts/OFL.txt), SIL Open Font License.
