# Lecture 1 — Fundamentals of AI & ML

> **Course:** Qualcomm Academy — AI Upskilling Certificate: Technical Foundations
> **Lecture length:** ~1 hour 9 minutes
> **One-line summary:** AI is the big umbrella; machine learning is how machines learn patterns from data instead of fixed rules; deep learning and LLMs sit inside that. Everything runs on one loop — data → train → evaluate → deploy → monitor.

---

## 1. What is AI?

Artificial Intelligence is technology that behaves in ways we associate with human intelligence:

- understanding language
- spotting patterns
- perceiving the world (images, sound)
- solving problems and reasoning
- learning from experience
- making decisions

### Where AI is used

| Area | Example impact discussed in the lecture |
|------|------------------------------------------|
| Healthcare | Large cost savings projected (~$150B/year by 2026) |
| Finance | Cost reduction projected (~22% by 2030) |
| Transport | Accident reduction potential (up to 90%) |
| Education | Learning outcome improvement (~30%) |
| Environment | Greenhouse-gas reduction (~4% by 2030) |

> These are projections shown in the lecture, not verified facts — treat them as "why companies care about AI", not as numbers to quote.

### Three kinds of AI

```mermaid
flowchart TD
    AI[Artificial Intelligence] --> N[Narrow AI<br/>one specific task]
    AI --> G[Generative AI<br/>creates new content]
    AI --> AGI[AGI<br/>human-level, still theoretical]
    N --> N1[Siri / Alexa]
    N --> N2[Face recognition]
    N --> N3[Netflix / Amazon recommendations]
```

- **Narrow AI** — great at one job, useless outside it. Almost everything we use today is narrow AI.
- **Generative AI** — creates or improves content: text, images, designs.
- **AGI (Artificial General Intelligence)** — a machine as generally capable as a human. Theoretical for now.

---

## 2. Core vocabulary (the words everyone throws around)

| Term | Simple meaning |
|------|----------------|
| **Data** | Raw facts or observations |
| **Dataset** | An organised collection of data used for analysis or training |
| **Data science** | Statistics + computing + domain knowledge, used to extract insight from data |
| **Big data** | Data so large/fast/messy that normal tools struggle — described by the 5 Vs: **Volume, Velocity, Variety, Veracity, Value** |
| **Algorithm** | A defined step-by-step procedure to solve a problem |
| **Machine learning (ML)** | Systems that learn patterns from data instead of following only hand-written rules |
| **ML model** | The learned function/representation produced after training on data |
| **Training** | Fitting a model to examples so it learns the pattern |
| **Evaluation** | Checking how well the model performs — ideally on data it never saw |
| **Inference** | Using the trained model on new input to get a prediction/output |
| **Computer vision** | AI that interprets images/video (e.g. self-driving cars) |
| **NLP** | Natural Language Processing — AI that handles human language (assistants, translation) |
| **LLM** | Large Language Model — a big model trained on huge amounts of text to understand and generate language |
| **RAG** | Retrieval-Augmented Generation — the model first *retrieves* relevant external info, then generates an answer grounded in it |
| **Neural network** | Interconnected units (inspired by brain neurons) that learn patterns from data |
| **AI agent** | A system that doesn't just answer once — it reasons, plans, acts, observes results and learns from feedback while chasing a goal |

### Training vs Inference — don't mix these up

```mermaid
flowchart LR
    subgraph Training["🏋️ Training (learning time)"]
        D1[Examples with answers] --> M[Model learns patterns]
    end
    subgraph Inference["⚡ Inference (using time)"]
        I1[New input] --> M2[Trained model] --> O[Prediction / output]
    end
    M --> M2
```

- **Training** = studying for the exam (slow, heavy, done occasionally)
- **Inference** = writing the exam (fast, done every time a user asks)

---

## 3. The AI workflow

Building an AI system is a loop, not a straight line. Deployment is **not** the end.

```mermaid
flowchart LR
    A[Define problem] --> B[Get data]
    B --> C[Clean & prepare]
    C --> D[Choose / build model]
    D --> E[Train]
    E --> F[Evaluate]
    F -->|not good enough| D
    F -->|good enough| G[Deploy / serve]
    G --> H[Monitor in real use]
    H -->|data or performance drifts| B
```

Key idea: after launch you must **watch** the system. Real-world data changes, so models need retraining and updates.

---

## 4. All about data

Models are only as good as their data. The data pipeline:

```mermaid
flowchart LR
    A[Collection] --> B[Cleaning]
    B --> C[Transformation]
    C --> D[Integration]
    D --> E[Visualisation]
    E --> F[Decisions]
```

- **Collection** — gathering raw data from sources
- **Cleaning / cleansing** — removing errors, duplicates, missing values
- **Transformation** — converting data into a usable format/scale
- **Integration** — combining data from multiple sources into one place
- **Visualisation** — charts/graphs so humans can actually see patterns
- **Data analytics** — examining data to find patterns that support decisions

### The statistics underneath

- **Probability** — measuring uncertainty ("how likely is this?")
- **Hypothesis** — a claim you test against data
- **Inferential statistics** — generalising from a small sample to a big population, with confidence

---

## 5. Machine learning

> ML = instead of writing rules by hand, show the machine many examples and let it learn the pattern itself.

Example: Netflix recommendations. Nobody wrote a rule "if user watched X, suggest Y" for every movie — the system learned viewing patterns from data.

### ML lifecycle

```mermaid
flowchart LR
    A[Problem + data prep] --> B[Split data<br/>train / test]
    B --> C[Train model]
    C --> D[Evaluate]
    D -->|weak| C
    D -->|strong| E[Deploy]
    E --> F[Monitor]
    F --> A
```

### Four types of learning

| Type | How it learns | Simple example |
|------|---------------|----------------|
| **Supervised** | From labelled examples (input + correct answer) | Spam filter trained on emails marked spam/not-spam |
| **Unsupervised** | Finds structure in unlabelled data by itself | Grouping customers into segments nobody defined |
| **Semi-supervised** | Small labelled set + large unlabelled set | A few tagged photos help organise thousands of untagged ones |
| **Reinforcement** | Trial and error — rewards for good actions, penalties for bad | Game-playing AI that learns by winning/losing |

```mermaid
mindmap
  root((Types of Learning))
    Supervised
      Labelled data
      Predict known output
    Unsupervised
      Unlabelled data
      Find hidden groups
    Semi-supervised
      Little labelled
      Lots of unlabelled
    Reinforcement
      Rewards & penalties
      Learn by doing
```

---

## 6. ML models

A model is a **learned mathematical mapping**: input → output.

Building one:
1. Choose an approach that fits the problem
2. Prepare representative data
3. Train
4. Validate (check on unseen data)
5. Iterate — repeat until good enough

### Common tasks

- **Classification** — put input into a category (spam / not spam, cat / dog)
- **Regression** — predict a continuous number (price, temperature)

### Training data vs validation data

- **Training data** teaches the model.
- **Validation data** checks whether it truly learned or just memorised.
- More data ≠ automatically better. Biased, noisy or unrepresentative data makes a bad model, no matter the size.

---

## 7. Inference, fine-tuning and on-device AI ⭐

This is the part Qualcomm cares most about — and the most practical part for building real products.

### Inference
Running a trained model to get outputs. Example from the lecture: language translation, where the model generates output text token by token.

### Fine-tuning
Taking an already-trained (pre-trained) model and training it a bit more on a narrow task/domain so it specialises.

```mermaid
flowchart LR
    A[Pre-trained model<br/>general knowledge] --> B[+ task-specific examples]
    B --> C[Extra training]
    C --> D[Fine-tuned model<br/>specialist]
    D --> E[Evaluate]
```

### On-device inference ⭐
Running the model **locally on the device** (phone, board, laptop) instead of sending everything to the cloud.

Why it matters:
- ⚡ **Faster** — no network round-trip
- 🔒 **Private** — data never leaves the device
- 📶 **Works offline** — no internet needed
- 🔋 **Trade-off** — limited by device power, heat and memory

> Real-world link: voice assistants and live call-screening features both get better when AI runs on-device — private, fast, and working even with poor connectivity.

---

## 8. Neural networks & deep learning

A **neural network** is layers of connected units. Each unit takes inputs, applies weights, and passes a signal forward. During training, the weights adjust until the output gets accurate.

```mermaid
flowchart LR
    subgraph Input
        I1((x1))
        I2((x2))
        I3((x3))
    end
    subgraph Hidden["Hidden layer"]
        H1(( ))
        H2(( ))
        H3(( ))
        H4(( ))
    end
    subgraph Output
        O1((y))
    end
    I1 --> H1 & H2 & H3 & H4
    I2 --> H1 & H2 & H3 & H4
    I3 --> H1 & H2 & H3 & H4
    H1 & H2 & H3 & H4 --> O1
```

**Deep learning** = neural networks with many layers. More layers = the model learns features in hierarchy (edges → shapes → faces).

Known architectures: CNNs (images), RNNs (sequences), Transformers (language).

### AI vs ML vs Deep Learning

```mermaid
flowchart TD
    subgraph AI["🤖 Artificial Intelligence — the whole field"]
        subgraph ML["📊 Machine Learning — learns from data"]
            DL["🧠 Deep Learning — deep neural networks"]
        end
    end
```

Each inner circle is a subset of the outer one, and needs more data + compute as you go in.

---

## 9. Large Language Models (LLMs)

- Trained on massive text to understand and generate language.
- **Autoregressive generation:** predict the next token from everything so far, append it, repeat.

```mermaid
flowchart LR
    A["'The cat sat on'"] --> B[predict next token]
    B --> C["'the mat'"]
    C --> D[append & repeat]
    D --> B
```

- **Transformers** are the architecture behind modern LLMs — they model how every part of a sequence relates to every other part, in context.

---

## 10. Platforms, runtimes, frameworks

Three layers of the tooling stack — easy to confuse, so remember it like this:

| Layer | Job | Analogy |
|-------|-----|---------|
| **ML platform** | End-to-end lifecycle: data → training → deployment → management | The whole kitchen |
| **ML runtime** | Libraries/environment that actually run the trained model efficiently on hardware | The stove that cooks |
| **ML framework** | Pre-built components to build, train and evaluate models (e.g. PyTorch, scikit-learn) | The recipe + utensils |

---

## 🔑 Key takeaways

1. AI ⊃ ML ⊃ Deep Learning. LLMs are deep-learning models for language.
2. Training = learning; inference = using. Never confuse them.
3. The workflow is a loop — deploy, monitor, retrain.
4. Data quality beats data quantity.
5. Four learning types: supervised, unsupervised, semi-supervised, reinforcement.
6. Fine-tuning specialises a pre-trained model; on-device inference runs it locally for speed + privacy.
7. Platforms manage the lifecycle, runtimes execute models, frameworks help build them.

## ❓ Open questions

- What exactly are the inference KPIs (latency, throughput, power?) — check the slide at ~49:53.
- How small can a model get and still run well on a phone for voice tasks?

---

*Study notes summarised in original words from Qualcomm Academy's AI Upskilling Certificate: Technical Foundations — Lecture 1: Fundamentals of AI & ML.*
