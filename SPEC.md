# Santa's Bahn Plan — Advent day 10

Accept one CSV and a natural-language question. A local Ollama LLM emits a typed
plan: lookup, prediction, or clarification. Python validates the plan before any
execution; no generated Python, SQL, shell commands, or eval are executed.

Lookup supports row selection, count, sum, mean, minimum, and maximum with AND
filters. Predictions use observed target values as training labels and missing
target values as query rows. The LLM selects classification or regression and
explicit features. Query filters select prediction rows, never training rows.
Before fitting, a pre-flight step checks live TabPFN limits and task fit, and drops
constant, identifier-like, or unseen-category features. Regression returns the
median, an 80% interval and the mean; classification returns probabilities. Both
return SHAP feature importance and a plain-language summary built from the numbers.
Unsupported or ambiguous questions return a clarification instead of invented data.

Santa is considering Deutsche Bahn for Christmas deliveries. The primary demo
uses real ICE arrivals at Berlin Hbf in December 2024: 800 observed arrivals
before December 24 and 20 masked Christmas Eve outcomes. Only schedule-time
features survive preparation. Separate holdout truth is used for evaluation and
never passed to the agent. This is a retrospective backtest, not a live forecast.

Acceptance criteria:
- Recorded arrival-delay lookup returns the exact recorded value and never calls TabPFN.
- Missing Christmas Eve arrival delays route to TabPFN regression.
- A classification question can use TabPFNClassifier and returns class probabilities.
- Predictions report pre-flight checks, uncertainty and feature importance.
- Target and feature validation prevent target leakage and invalid columns.
- Missing labels, inadequate context, and provider failures produce useful errors.
- CLI returns a readable answer and optionally writes the full JSON evidence.
- Automated tests need neither credentials nor a model download; live checks are separate.
- A retrospective rail buffer question returns an exact recorded-data lookup beside
  a ranked, explicitly uncalibrated q90-based planning decision.
- Repeated chronological evaluation compares TabPFN against overall, service and
  hour median baselines trained only on prior arrivals.

Implementation order: validated lookup engine → prediction executor → Ollama planner
and CLI → real rail dataset, Santa story, live verification, evaluation and documentation.
