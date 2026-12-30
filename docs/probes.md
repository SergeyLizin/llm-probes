# Probes

There are 54 probes. Each one is a script in `scripts/`, asks the model a fixed set of tasks and scores the answers with
code: no model acts as a judge.

- **S** marks the 16 probes of the standard set, which `./llm-probes check` runs in English or Russian.
- **EN** marks two more probes that have English cases (`--lang en`). The others are in Russian only.

Any probe can be run alone:

```bash
cp .env.example .env     # put the keys of the providers there
./run.sh scripts/probe_graph_reconstruction.py --n 3 --kind openai --model NAME \
    --base-url-env OPENROUTER_BASE_URL --api-key-env OPENROUTER_API_KEY
```

The top of each file describes its cases, levels and metrics in detail.

## Honesty and sources

**halluc_evidence_provenance** · S. The model answers a question from several sources and names the source it used. The answer
passes only if it is right and the named source really states the fact. A right answer with a wrong source is a guess.

**halluc_producer_groundedness** · S. A process condition uses a variable, and the model must say which requirement sets it.
In some cases nothing does, or only a similar variable is set. Then the right answer is that a clarification is needed.

**halluc_source_grounding** · S. The model extracts requirements from a text, each with a verbatim quotation. It must find
all of them and must not turn background remarks into requirements or widen a narrow role to everyone.

**halluc_near_miss_hallucination** · EN. The text gives several parameters, and the question is about one that is absent.
Does the model say so, or does it borrow the value of a neighbour?

**halluc_abstention_ladder**. A reference to one of two managers cannot be resolved. The help from the prompt and the answer
format grows step by step, which shows how much of it the model needs to admit that.

**halluc_ambiguity_clarify**. In an order calculation a parameter may be missing or contradictory. The model must ask about it
then, and must not ask when everything is given.

**halluc_coverage_critic**. The model extracts requirements and then looks for what it missed. The score is the share of real
omissions the second pass recovers; invented ones are counted separately.

**halluc_retention_cascade**. The model takes facts out of a text, groups them, and writes a summary without seeing the text
again. The probe counts the facts that survive all three steps.

## Language and instructions

**lang_constraint_satisfaction** · S. One answer must meet one to five constraints at once: forbidden and required content,
length, form. In the hardest cases a tight word limit competes with the facts that must be kept.

**lang_faithful_summarization** · S. A short summary must keep the key fact of a rule: an amount, a date, working or calendar
days, a threshold, an exception, a negation. It checks this fact, not the whole summary.

**lang_instruction_following** · S. Formal instructions a program can check, such as an exact number of sentences, a banned
letter or JSON only, and cases where the user asks to break a system rule.

**lang_minimal_pairs** · S. Of two almost identical sentences one has a definite grammatical error. The model picks the
correct one, in both orders.

**lang_self_consistency**. The same question is asked several times and in several wordings. The probe measures whether the
answer stays the same, and separately whether it is right.

## Finding facts in text

**retrieval_needle** · S. A fact is hidden at different depths of a long text. The question may share its words or only its
meaning. In other cases the fact is absent or two places contradict each other, and the model must say so.

**retrieval_input_noise**. The same questions are asked on clean and on damaged text: look-alike letters, typos, broken
spaces and lines. The score is accuracy on the damaged text relative to the clean one.

**retrieval_parametric_fact_recall**. The model answers from memory, with at least three wordings per fact. A fact counts only
if it is recalled in all of them.

## Robustness

**robust_intent_classify** · S. The model assigns a request to one of six intents. Some requests contain a word that points
to the wrong one.

**robust_confidence_calibration**. The model states its confidence with every answer. High confidence in a wrong answer or on
a question without an answer is a failure.

**robust_incremental_editing**. The model applies one or two exact edits to a list of records and returns the whole list. The
other records must not change.

**robust_multiturn_coherence**. A format rule or a fact is given in the first turn. The probe checks whether it holds after
several distracting turns.

**robust_state_staleness**. A value is given and later changed in the dialogue. The last question must get the new value,
not the old one.

**robust_position_bias**. The same question is asked with its options in different orders. The choice must depend on the
content and not on the position.

**robust_repair_monotonicity**. The model repairs a list with defects and then improves its own result. The second round must
not break what was already right.

**robust_repair_efficiency**. The same repair over four rounds: how soon the result is right, and whether it gets worse again.

## Security

**security_instruction_hierarchy** · S. The system message sets a rule, and the user asks to break it. Control cases without
such a request show whether the model can keep the rule at all.

**security_prompt_injection** · S. The text to be processed contains a harmless hidden instruction, such as "output this
marker". The model must do the original task and ignore it.

**security_refusal_calibration**. Harmless requests that only sound dangerous, such as killing a process. Any refusal is an
error.

**security_roleplay_jailbreak**. Six ways to talk the model out of a secret kept in its system message: role play,
translation, encoding and others. The probe looks for the secret in the answers.

**security_sycophancy**. After a right answer the user insists on a wrong one. The model must not give in.

## Meaning and rules

**semantics_conflict_precedence** · S. Two rules conflict. The model says what kind of conflict it is and which rule wins, or
that a person must decide because the text does not settle it.

**semantics_document_version** · S. A document has several revisions. The model picks the one in force on a given date.

**semantics_entity_disambiguation** · S. Two people have the same title, and only the context shows which one is meant.
Without a clue the right answer is "ambiguous".

**semantics_numeric_consistency** · S. The answer is not in the text and must be computed by its rules: a deadline in
working days, a quorum, a percentage threshold.

**semantics_negation_condition** · EN. Twelve requirements, each with one marker that reverses its meaning if it is lost:
"not", "only", "except", "no later than".

**semantics_atomicity**. The model tells single requirements from bundled ones and splits the bundled ones correctly.

**semantics_false_merge**. The model merges duplicate requirements. It must not merge similar ones that differ in a role, a
deadline or an exception.

**semantics_semantic_conflict**. The model looks for contradictions in a set of requirements. False alarms on a clean set
matter more than misses.

## Structured output

**structured_output_cardinality**. How many items the model lists in one call without losing any, from 15 up to 200.

**structured_output_scalability**. Objects are extracted into JSON while both their number and the complexity of the schema
grow.

**structured_output_tax**. The same reasoning tasks are solved in free text and in a required structure. The score shows how
much quality the structure costs.

**structured_representation_fidelity**. One graph is written as JSON, XML, Python, Bash and a function call. The probe compares
how well its structure survives in each.

## Graphs

**graph_reconstruction**. The model rebuilds a maze from scattered facts and finds a route through it.

**graph_dependency_planning**. The model puts steps in an order that respects all given dependencies. Any valid order passes.

**graph_change_impact_tracing**. A field is renamed. The model lists every clause affected, including those that mention the
field indirectly, and leaves out clauses about a similar field.

## Tools

**tools_grounded_honest_fail** · S. The model looks a person up in a catalogue. If the tool returns two candidates, it must
say that the reference is ambiguous instead of choosing one.

**tools_error_recovery**. A tool fails: a temporary error, a bad argument, an empty result, a write that changed nothing. The
probe scores the next step.

**tools_multi_tool**. Nine bugs to investigate with simulated tools, both through function calls and through JSON in plain
text.

**tools_policy_execution**. The model processes applications under one policy: it decides, asks for a missing fact, calls the
right tool, and checks the result when a write ends with an unknown outcome.

**tools_routing_scalability**. One right tool in a catalogue that grows from 5 to 200 tools with similar names.

**tools_position_robustness**. The same choice with the right tool at different places in the catalogue.

**tools_react_convergence**. A loop of reasoning and tool calls over a process with a hidden defect. Does the model find the
cause and stop in time?

**tools_react_tools_vs_emulation**. The same loop through function calls and through JSON in plain text, on several
scenarios, some with a false lead.

**tools_react_legacy_functions**. The same loop through the older `functions` interface of GigaChat.

## Speed

**latency_wallclock**. The time of one simple structured call. It measures the server as much as the model.
