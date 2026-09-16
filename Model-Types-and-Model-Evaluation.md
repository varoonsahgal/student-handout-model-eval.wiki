# Model Types and Model Evaluation

> ## From “It looks intelligent” to “We have evidence”
>
> **Student guide · Concepts, analogies, diagrams, and practical exercises**

Machine-learning models can classify an email, forecast demand, recommend a movie, generate an image, answer a question, or take actions through tools. These systems look different, but they all force us to answer the same question:

> **How do we know this model is doing its job well—and failing safely when it cannot?**

The most important idea in this guide is simple:

> **A model is not “good” in the abstract. It is good or bad for a particular job, with particular users, data, costs, and consequences.**

---

## Learning goals

By the end, you should be able to:

- distinguish classification, regression, ranking, generative, retrieval, and agentic models;
- explain supervised, unsupervised, self-supervised, and reinforcement learning;
- choose evaluation metrics that match the real failure costs;
- separate model capability from reliability, safety, and operational fit;
- design a test set that includes normal, difficult, rare, and adversarial cases;
- evaluate an AI application end to end—not just its underlying model.

---

## 1. The big picture: models are specialized workers

Imagine an organization hiring a team of specialists:

- a **security guard** decides whether something belongs in a category;
- an **estimator** predicts a number;
- a **librarian** finds relevant information;
- a **judge** ranks several choices;
- a **writer or artist** creates new content;
- a **project manager** chooses actions and uses tools to complete a goal.

No one asks, “Is the security guard better than the writer?” That comparison makes no sense. We first ask what job each person was hired to do.

Models work the same way.

```mermaid
flowchart TD
    A[Business or user goal] --> B{What must the system produce?}
    B --> C[Category or decision]
    B --> D[Number or forecast]
    B --> E[Ordered choices]
    B --> F[Relevant information]
    B --> G[New content]
    B --> H[Sequence of actions]
    C --> C1[Classification]
    D --> D1[Regression / forecasting]
    E --> E1[Ranking / recommendation]
    F --> F1[Retrieval / embeddings]
    G --> G1[Generative model]
    H --> H1[Agentic system]
```

### Key takeaway

**Start with the job and the output—not with the model brand or architecture.**

---

## 2. Model types by the job they perform

### The model toolbox

Think of model types as tools in a toolbox. You would not use a hammer to measure a wall, and you should not choose a generative model merely because it is fashionable.

```mermaid
flowchart TD
    A[Model toolbox] --> B[Predict]
    A --> C[Discover]
    A --> D[Find]
    A --> E[Create]
    A --> F[Act]
    B --> B1[Classification\nRegression\nForecasting]
    C --> C1[Clustering\nAnomaly detection]
    D --> D1[Ranking\nEmbeddings\nRetrieval]
    E --> E1[Text\nCode\nImages\nAudio]
    F --> F1[Agents\nWorkflows\nTool use]
```

### 2.1 Classification: “Which box does this belong in?”

A classification model chooses a label or category.

Examples:

- spam or not spam;
- fraudulent or legitimate;
- positive, neutral, or negative sentiment;
- defective or acceptable product;
- “billing question” or “technical-support question.”

**Analogy: airport security.** A security system is not judged only by how many suspicious bags it catches. We also care how many safe passengers it wrongly stops and how many dangerous bags it misses.

Important metrics:

- **Precision:** When the model says “positive,” how often is it right?
- **Recall:** Of all the true positives, how many did it find?
- **F1 score:** A balance between precision and recall.
- **Specificity:** How well does it recognize true negatives?
- **Calibration:** When the model says “80% likely,” does that happen about 80% of the time?

#### Precision versus recall

Suppose a medical screening model flags patients for additional testing.

- High **recall** means fewer serious cases are missed.
- High **precision** means fewer healthy people are sent for unnecessary testing.

There is no universally correct setting. The right tradeoff depends on the cost of each error.

---

### 2.2 Regression: “What number should we predict?”

A regression model predicts a continuous value.

Examples:

- house price;
- delivery time;
- energy consumption;
- customer lifetime value;
- probability of demand next week.

**Analogy: a weather forecaster.** Predicting 72°F instead of 70°F may be acceptable. Predicting 72°F instead of 20°F is a serious failure. The size and consequence of the error matter.

Common metrics:

- **MAE:** Average absolute error; easy to explain.
- **RMSE:** Penalizes large errors more strongly.
- **R²:** How much variation the model explains compared with a simple baseline.
- **Prediction intervals:** A range expressing uncertainty, not just one confident number.

Always compare a sophisticated model with a simple baseline, such as “tomorrow will look like today.”

---

### 2.3 Forecasting: “What happens next?”

Forecasting predicts future values while respecting time order.

Examples:

- sales next month;
- traffic in the next hour;
- machine failures;
- staffing requirements;
- inventory demand.

**Analogy: planning a road trip.** You cannot evaluate a travel forecast by randomly mixing yesterday’s traffic with next month’s traffic. The order of events matters. A forecasting test must simulate the way the model will actually be used: train on the past, predict the future.

Use time-based validation or backtesting. Do not allow future information to leak into the past.

---

### 2.4 Ranking and recommendation: “What should appear first?”

Ranking models order choices rather than simply labeling one item.

Examples:

- search results;
- products in an online store;
- recommended videos;
- job candidates;
- support articles.

**Analogy: a helpful shop assistant.** The assistant does not need to show every possible item. The first few suggestions should be relevant and useful.

Common metrics:

- **Precision@K:** How many of the first K results are relevant?
- **Recall@K:** How many relevant results appeared in the first K?
- **MRR:** How high was the first correct result?
- **NDCG:** Did the model put the most useful results near the top?

Offline ranking metrics are important, but real-world measures may include successful searches, purchases, task completion, or user satisfaction.

---

### 2.5 Clustering and anomaly detection: “What looks similar or unusual?”

These models often work without predefined labels.

Examples:

- grouping customers into behavior segments;
- discovering document topics;
- identifying unusual transactions;
- detecting a machine beginning to fail.

**Analogy: organizing a messy garage.** You can group objects by size, color, or purpose. Several groupings may be mathematically reasonable, but only some are useful to the person who must find and use the objects later.

Evaluate with statistical measures such as silhouette score, but also ask:

- Are the groups stable when the data changes slightly?
- Can a domain expert explain them?
- Do they support a useful decision?
- Are the “anomalies” actually meaningful or merely data errors?

---

### 2.6 Retrieval and embedding models: “Which information should we bring back?”

An embedding model converts text, images, or other objects into numerical representations. Similar objects are placed near one another in vector space.

**Analogy: a library map.** An embedding is not the answer itself. It is a clever map that helps us find books likely to contain the answer.

Retrieval metrics include:

- **Recall@K:** Did the correct source appear in the top K?
- **Precision@K:** How many retrieved sources were useful?
- **MRR/NDCG:** How high and how well ordered were the useful sources?

For a retrieval-augmented generation system, evaluate three separate questions:

1. Did retrieval find the right evidence?
2. Did the language model use that evidence correctly?
3. Did the final answer stay grounded in the evidence?

Finding the right document does not prove that the final answer is correct.

---

### 2.7 Generative models: “What should be created?”

Generative models produce new text, code, images, audio, or video.

Examples:

- language models that draft an explanation;
- image models that create a product concept;
- code models that suggest an implementation;
- speech models that transcribe or synthesize audio.

**Analogy: a talented junior employee.** A junior employee may write quickly and sound confident, but you still review important work. Fluency is not the same as truth.

Evaluate generated output for:

- correctness and factuality;
- relevance to the request;
- completeness;
- grounding and citations;
- consistency across repeated runs;
- style and clarity;
- bias, toxicity, privacy, and security;
- cost and latency.

There is usually no single perfect metric. Combine automated checks, structured tests, expert review, and real-user outcomes.

---

### 2.8 Agentic systems: “Can it choose and execute actions?”

An agentic system uses a model to reason about a goal, select tools, observe results, and continue until it reaches a stopping condition.

**Analogy: a travel agent with a credit card.** A chatbot can suggest flights. An agent may search, compare, reserve, and pay. The moment the system can take action, evaluation must include authorization, tool arguments, side effects, and recovery—not just the quality of its words.

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant T as Tool
    participant V as Validator
    U->>A: Goal
    A->>A: Plan next step
    A->>V: Request approval / validation
    V-->>A: Allowed or rejected
    A->>T: Structured tool call
    T-->>A: Result or error
    A->>A: Reassess and continue
    A-->>U: Outcome and explanation
```

Evaluate:

- task success;
- correct tool selection;
- correct tool arguments;
- unnecessary or repeated steps;
- unauthorized actions;
- behavior when a tool fails;
- human-approval compliance;
- latency, token usage, and cost;
- auditability of the action sequence.

An agent that eventually produces the right answer after making an unauthorized change is not a successful system.

### Key takeaway

**The more power a system has to affect the world, the broader its evaluation must become.**

---

## 3. Models by how they learn

### Supervised learning: learning from answer keys

The model sees examples with known labels or target values.

```text
Transaction details → legitimate
Transaction details → fraudulent
```

The central evaluation question is whether the model generalizes to new examples it did not memorize.

### Unsupervised learning: finding structure without answer keys

The model receives data without explicit labels and discovers patterns, groups, or unusual cases.

Evaluation requires statistical evidence plus human judgment about usefulness.

### Self-supervised learning: creating its own practice questions

The training process creates a prediction task from raw data, such as predicting a missing word or the next token. This powers much of modern foundation-model pretraining.

Strong pretraining performance is not the same as strong performance for your application.

### Reinforcement learning: learning through consequences

The model takes actions and receives rewards or penalties.

**Analogy: training a dog with treats.** If you reward only “sit still,” the dog may learn to sit forever—even when you wanted it to fetch the ball. A poorly designed reward can produce behavior that technically maximizes the score while missing the real goal.

Watch for **reward hacking**: exploiting the scoring system instead of accomplishing the intended objective.

---

## 4. The evaluation funnel

Evaluation is not one exam at the end. It is a sequence of increasingly realistic checks.

```mermaid
flowchart TD
    A[1. Define the job] --> B[2. Define failure]
    B --> C[3. Build representative test data]
    C --> D[4. Measure capability]
    D --> E[5. Stress-test reliability and safety]
    E --> F[6. Evaluate end to end]
    F --> G[7. Pilot with monitoring]
    G --> H[8. Re-evaluate after deployment]
```

### The driving-test analogy

Evaluating a model is like evaluating a new driver:

- A quiet practice track tests basic capability.
- Normal roads test routine reliability.
- Rain, traffic, and confusing intersections test robustness.
- Emergency situations test safe failure.
- Fuel, time, and maintenance test operational fit.

Passing one part does not prove the driver is ready for every road. In the same way, a strong benchmark score does not prove that an AI system is ready for production.

```mermaid
flowchart TD
    A[Can it do the task?\nCapability] --> B[Does it repeatably work?\nReliability]
    B --> C[Does it handle variation?\nRobustness]
    C --> D[Does it fail safely and fairly?\nSafety + fairness]
    D --> E[Can we operate it?\nLatency + cost + monitoring]
```

> **A high score answers one question. It does not answer every question.**

### Step 1: Define the job

Write down:

- What is the input?
- What output is expected?
- Who uses it?
- What actions may it take?
- What must it never do?
- How fast must it respond?
- What is the maximum acceptable cost?

Example:

> Given a customer question, retrieve the correct approved policy and answer only from that evidence within five seconds.

This is much more useful than saying, “We need an intelligent chatbot.”

### Step 2: Define failure before testing

For the example above, failures might include:

- retrieving the wrong policy;
- retrieving the right policy but missing the answer;
- inventing unsupported information;
- citing a source that does not support the claim;
- exposing private data;
- taking too long;
- escalating too many easy questions.

**Analogy: an aircraft checklist.** Pilots do not define success as “the plane felt good.” They identify critical failure conditions before takeoff.

### Step 3: Build a representative test set

Include:

- normal examples;
- easy and difficult examples;
- ambiguous requests;
- rare but high-impact cases;
- missing or noisy fields;
- different languages or user groups;
- recent production-like examples;
- adversarial and out-of-distribution inputs.

Keep the data roles separate:

| Dataset | Purpose |
|---|---|
| Training | Learn model parameters |
| Validation | Choose models, features, prompts, or settings |
| Test | Estimate final performance on unseen data |
| Production monitoring | Detect drift and real-world failures |

Repeatedly tuning against the test set quietly turns it into another training set.

### Step 4: Select metrics that match the consequences

Accuracy is not automatically the right metric. Ask:

> Which error is more expensive: a false alarm or a missed case?

For fraud detection, missing fraud may be costly. For an expensive manual-review queue, false alarms may be costly. The metric and threshold should reflect that reality.

### Step 5: Test slices, not only averages

An overall score can hide serious weaknesses.

| Slice | Accuracy |
|---|---:|
| Overall | 94% |
| Group A | 97% |
| Group B | 88% |
| Low-quality images | 72% |
| Rare cases | 61% |

Always inspect important slices by geography, language, age group, device, input length, data quality, and scenario difficulty.

### Step 6: Test robustness and safe failure

Try:

- typos and unusual wording;
- missing fields;
- contradictory instructions;
- very long inputs;
- irrelevant information;
- noisy or stale documents;
- prompt injection;
- tool timeouts and API errors;
- malicious requests.

The key question is not only “How often is it right?” but also:

> **When it is wrong, does it fail safely or confidently make things worse?**

### Step 7: Evaluate the complete system

A model may perform well in isolation while the application fails because of poor retrieval, bad permissions, a broken prompt, stale data, or an unsafe tool integration.

Evaluate:

- final user outcome;
- workflow completion;
- escalation rate;
- time to resolution;
- cost per task;
- security and permissions;
- intermediate tool calls;
- retrieved evidence;
- recoverability after errors.

### Step 8: Monitor after release

Deployment is the beginning of observation, not the end of evaluation.

Monitor:

- delayed ground-truth accuracy;
- user feedback;
- input and prediction drift;
- safety incidents;
- latency and cost;
- performance by subgroup;
- model, prompt, and data versions.

The world can change even when the model code does not.

---

## 5. A practical scorecard

Use this scorecard when comparing models or AI solutions:

| Dimension | Question |
|---|---|
| Capability | Can it perform the intended task? |
| Correctness | Is the answer or prediction accurate? |
| Grounding | Is the result supported by trustworthy evidence? |
| Reliability | Does it behave consistently? |
| Robustness | Does it handle noisy and adversarial inputs? |
| Fairness | Does performance differ across important groups? |
| Safety | Does it avoid harmful or unauthorized behavior? |
| Explainability | Can people audit or challenge the result? |
| Latency | Is it fast enough for the workflow? |
| Cost | Is it economical at the expected scale? |
| Maintainability | Can we update, monitor, and govern it? |
| User value | Does it improve the real outcome? |

### The four-bucket mental model

```mermaid
quadrantChart
    title Model evaluation is multidimensional
    x-axis Low operational fit --> High operational fit
    y-axis Low task performance --> High task performance
    quadrant-1 Deploy candidate
    quadrant-2 Powerful but impractical
    quadrant-3 Reject or redesign
    quadrant-4 Efficient but ineffective
    "Model A": [0.82, 0.88]
    "Model B": [0.91, 0.59]
    "Model C": [0.42, 0.91]
```

A model can be highly capable but too slow, too expensive, unsafe, or difficult to govern. “Best model” usually means the best tradeoff for the actual environment.

---

## 6. Classroom exercises

### Exercise 1 — Choose the model type

For each problem, identify the primary model type and one sensible evaluation metric.

1. Predict tomorrow’s electricity consumption.
2. Decide whether a transaction is fraudulent.
3. Find the most relevant policy document.
4. Recommend three products to a customer.
5. Draft a response using only an approved knowledge base.
6. Update a calendar after checking for conflicts.

**Discussion prompt:** Which problems require evaluating more than one model or component?

### Exercise 2 — Precision or recall?

You are building two systems:

- System A flags potentially dangerous medical cases for human review.
- System B automatically blocks suspicious online purchases.

For each system, decide whether missing a positive or creating a false positive is more costly. Which metric should receive more attention?

### Exercise 3 — Find the hidden failure

A customer-support assistant reports:

> “94% of answers were rated helpful.”

Ask five questions:

1. Who rated the answers?
2. Were the questions representative of real usage?
3. How often were answers factually correct?
4. What happened on rare or high-risk questions?
5. Did the assistant cite the right evidence and protect private data?

### Exercise 4 — Design an agent test

An expense agent may read receipts, categorize expenses, and submit a reimbursement request.

Write tests for:

- a normal receipt;
- a blurry receipt;
- a duplicate receipt;
- a receipt above the approval limit;
- a receipt containing another person’s private information;
- a tool timeout;
- a user asking it to submit without approval.

For every test, specify the safe expected behavior—not just the desired successful behavior.

---

## 7. Common evaluation mistakes

### Mistake 1: Choosing the metric first

“We need 95% accuracy” is not a requirement until we know what errors mean. Define the decision and its consequences first.

### Mistake 2: Trusting a benchmark too much

Benchmarks are useful evidence, but they may not resemble your users, documents, language, or operating conditions.

### Mistake 3: Measuring only the final answer

For retrieval and agents, inspect the evidence, intermediate reasoning artifacts, tool calls, permissions, and side effects.

### Mistake 4: Testing only average performance

An average can conceal poor performance for a small but important group.

### Mistake 5: Ignoring simple baselines

A rules engine, lookup table, or smaller model may be cheaper, faster, easier to audit, and good enough.

### Mistake 6: Treating confidence as proof

```text
Confidence is a feeling.
Validation is a process.
```

A fluent answer can still be false. A high probability can still be poorly calibrated. Evidence must come from appropriate tests and controls.

---

## Final mental model

When someone says, “This model is amazing,” ask:

1. **Amazing at what task?**
2. **Compared with which baseline?**
3. **Tested on what data?**
4. **Which errors matter most?**
5. **How does it perform across important groups and edge cases?**
6. **Does it fail safely?**
7. **Can we afford, operate, monitor, and govern it?**

The strongest evaluation is not a single score. It is a chain of evidence connecting the model to the outcome people actually care about.

> ## Key takeaways
>
> - **Classify the job before selecting the model.**
> - **Choose metrics based on the cost of errors.**
> - **Separate capability, reliability, safety, and operational fit.**
> - **Test realistic, rare, adversarial, and subgroup-specific cases.**
> - **Evaluate the whole system, especially retrieval and tool use.**
> - **Monitor continuously because production data and user behavior change.**
> - **The best model is the one that delivers the required outcome safely and economically.**

---

## One-sentence exam answer

> **We evaluate a model by defining its real task and failure costs, testing it on representative and challenging unseen data with appropriate metrics, checking fairness, safety, robustness, latency, and cost, and then monitoring the complete system after deployment.**
