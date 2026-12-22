# Grounded checker

Check which statements in a support answer are supported by a policy. The
reference is the only source of truth for this check.

## What did you build?

I built a Python CLI that checks an AI answer against a reference policy. It
extracts sentence and clause claims, uses MiniLM to find related policy text,
and uses DeBERTa natural language inference to classify the relationship.
The JSON response includes each claim, its verdict and evidence when available.
The project runs locally without a paid API and includes examples and tests.

## What would you change with more time?

My first priority would be a larger, manually labeled evaluation set. I would
include paraphrases, changed deadlines, negation, exceptions and invented
details. I would measure how often the checker incorrectly marks an unsupported
claim as supported.

I would use those results to compare word matching, direct NLI and the hybrid
on the same cases. I would then improve claim extraction and retrieval of
surrounding policy restrictions where the evaluation shows failures.

## Run

Use Python 3.11. From this directory, create an environment and install the
dependencies.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the mixed example with one command.

```sh
python -m grounded_checker --reference examples/policy.txt --answer examples/mixed.txt
```

The first run downloads two public models from Hugging Face. This requires
internet access and disk space. Later runs can use the cached weights. No API
key or paid service is needed. Use `--top-k` to change the number of policy
sentences retrieved per claim.

Try `examples/supported.txt` and `examples/unsupported.txt` with the same
policy. Output is a JSON array containing each claim, its verdict and the
policy passage used for the verdict when available.

## Example responses

These terminal-style images show the actual CLI output from local runs.
The JSON is also available by running the commands above.

### Supported

![Supported response](docs/screenshots/supported.png)

### Unsupported

![Unsupported response](docs/screenshots/unsupported.png)

### Mixed

![Mixed response](docs/screenshots/mixed.png)

## How it works

```text
policy -> sentences -> embeddings --+
                                    | -> rank passages -> NLI -> JSON
answer -> sentence-sized claims ----+
```

The claim extractor splits sentences and some coordinated clauses using a
small list of common policy verbs. It preserves shared subjects in supported
patterns. The MiniLM encoder ranks policy sentences by cosine similarity. By default
the highest ranked sentence is checked with a DeBERTa natural language
inference model. An exact sentence match is accepted directly. Increase
`--top-k` to check more sentences. Entailment maps to supported, contradiction to contradicted,
and neutral to unsupported. Conflicting predictions produce needs_review.
Unsupported means the selected evidence did not establish the claim.

## Design decisions

I started with the support team's problem. An answer can contain a correct
statement and an invented detail in the same response. I wanted to show the
verdict and evidence for each claim so a reviewer could see what needs fixing.

I considered these approaches before choosing the current design.

| Approach | Benefit | Trade-off |
|---|---|---|
| Word matching | Fast, simple and easy to test | A change from 30 to 60 days can look like a close match |
| Semantic similarity | Finds policy sentences with similar meaning | Similar sentences can disagree |
| Natural language inference (NLI) | Classifies support, contradiction or neutral evidence | Can misread numbers, negation and exceptions |
| Retrieval augmented generation (RAG) | Useful when an assistant needs to find sources and generate an answer | The answer already exists here, so I reused retrieval without generation |
| Pydantic | Validates the shape of structured results | Does not check whether a claim is true |

I chose semantic retrieval followed by NLI. Retrieval selects a related
policy sentence, then NLI compares its meaning with the claim. For example,
the policy might allow returns within 30 days while the answer says 60 days.
The sentences are related, but their relationship needs a separate check.
I used Python dataclasses and JSON for results to keep the result format
simple. The models run locally without a paid API.

### Why combine retrieval and NLI?

The two stages answer different questions. Retrieval asks which policy
sentence is most relevant. NLI asks whether that sentence supports,
contradicts or leaves the claim unanswered.

For example, suppose the policy says “Returns are allowed only within 30
days” and the answer says “Returns are allowed within 60 days.” The sentences
are closely related, so retrieval should find the policy sentence. NLI then
has the opportunity to identify the conflict. A high similarity score alone
cannot establish support.

I chose this design to allow some variation in wording while keeping the
evidence visible in the output. Retrieval can also reduce the number of NLI
comparisons as policies grow. The trade-off is two model downloads, more
runtime dependencies and the possibility of missing the right evidence.
For short policies, direct NLI or simple rules may be sufficient. I would
compare those approaches on a larger labeled set before claiming the hybrid
is more accurate or faster.

I split the answer into sentences and added rules for common coordinated
clauses. For example, “Refunds go to the original card and arrive within
24 hours” becomes two claims. “Customers can return shoes and jackets”
stays together. The rules preserve some conditional sentences when splitting
could change their meaning.

During the first model run, checking several neighboring passages produced
incorrect verdicts on the examples. I changed the default to the highest
ranked sentence and added a direct match for identical sentences. The three
examples then produced the expected results. This is a small check of the
pipeline, and it does not establish accuracy on new policies.

## What I would improve

I would build a larger, manually labeled evaluation set with paraphrases,
changed deadlines, exceptions and claims spanning multiple sentences. I
would compare word matching, direct NLI and retrieval plus NLI on the same
set. I would pay particular attention to unsupported claims marked supported.

I would also test how to include surrounding restrictions without introducing
unrelated evidence. For short policies, checking the full policy may work
better. For longer policies, retrieving passages with their section context
may help. I would use the evaluation results to choose between them.

## Tests

```sh
python -m unittest discover -s tests -v
```

To include the local model integration test after installation, run

```sh
RUN_MODEL_TESTS=1 python -m unittest discover -s tests -v
```

The unit tests use a stub backend and need only Python. They cover the three
examples, empty references, conflicting predictions and basic input handling.
They verify pipeline behavior. The local model was also run on all three
examples and returned the expected verdicts after adjusting retrieval to
use the top sentence by default. Real model predictions can differ on other
inputs. Run the CLI on all three examples to inspect them.

## Limitations

Clause extraction handles a limited set of patterns. It can miss claims or
misread conjunctions, negation and conditions. Sentence splitting can also
misread abbreviations. Retrieval can miss relevant evidence, including
restrictions in neighboring sentences. Exact matches can also miss
restrictions elsewhere in the policy. NLI models can misread numbers,
negation and conditions. The checker can also accept a claim based on one
passage while missing a conflict elsewhere. Its verdicts need human review
before consequential use. Long passages exceeding the NLI input limit cause
an error so that evidence is not silently truncated.

One change I would make next is to evaluate against a larger manually labeled
set of policy claims, especially changed deadlines and exceptions. I would
measure false supported verdicts and compare retrieval against direct NLI on
short policies before choosing retrieval settings.

## References

- [Sentence Transformers retrieval guide](https://sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [DeBERTa NLI model card](https://huggingface.co/cross-encoder/nli-deberta-v3-base)
- [FEVER](https://arxiv.org/abs/1803.05355) for claim verdict categories
- [FActScore](https://arxiv.org/abs/2305.14251) for claim-level evaluation
