# Milestone 1 — What makes a good cluster?

A reviewer should be able to name one specific customer experience or event that every question in a group measures. Compare the object, the event and the reference point. Then inspect each answer scale and the direction of its responses before treating any two questions as duplicates.

For this sample, assume one order shipped in a box, one promised delivery date, and a refund section about that order. “On time” means by the promised date. “The money” in Q10 refers to the refund. The sample CSV preserves the wording a model will see, including that ambiguous reference.

## Expected groups for human review

| Measure | IDs | Why they belong |
| --- | --- | --- |
| Arrival by the promised date | Q01, Q02, Q03 | Each asks whether the order met its deadline. Q02 reverses the meaning of Yes. |
| Elapsed delivery time | Q04 | A day count alone cannot tell us whether the order met its deadline. Keep this singleton visible. |
| Outer packaging condition at arrival | Q05, Q06, Q07 | All three assess damage to the box. Yes indicates damage in Q05 and an intact box in Q06. Q07 distinguishes degrees of damage. |
| Refund approval | Q08, Q09 | Both ask about the retailer’s decision on the request. |
| Refund received in the account | Q10, Q11, Q12 | Each asks whether the customer can see the money in the account. |

For example, an order promised for Friday that arrives Saturday yields No for Q01 and Yes for Q02. A reviewer should group them and flag their opposite response directions. For a refund approved Monday that still has no account credit Tuesday, Q08 yields Yes and Q10 yields No. Those answers describe two separate events that can occur days apart. Keep the questions in separate groups.

## Planned pipeline

```mermaid
flowchart TD
    A["CSV · ID, original question, answer scale"] --> B["Load rows with pandas"]
    B --> C["Encode question wording with all-MiniLM-L6-v2"]
    C --> D["Agglomerative clustering · cosine distance and complete linkage"]
    T["Adjustable distance threshold"] --> D
    D --> E["Suggested groups, including singletons"]
    E --> F["Visualize groups in Streamlit"]
    B --> F
    F --> G["Human review · name groups, split groups, mark duplicates"]
    E --> H["Export model suggestions to CSV"]
    G --> I["Export review decisions to CSV"]
```

The CSV contains only inputs. The table records human expectations for comparison with a later model run. Milestone 1 ends before embedding or clustering.
