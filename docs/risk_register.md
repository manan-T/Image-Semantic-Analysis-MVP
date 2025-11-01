# Risk Register

| ID | Area        | Description                                  | Likelihood | Impact | Owner     | Mitigation                              | Status |
|----|-------------|----------------------------------------------|------------|--------|-----------|-----------------------------------------|--------|
| R1 | Data        | Distribution shift on new scanners            | Medium     | High   | @you      | Monitor Dice on rolling holdout; retrain| Open   |
| R2 | Serving     | GPU OOM under concurrent requests             | Low        | High   | @you      | Rate limiting; batch size caps          | Open   |
| R3 | Compliance  | Dataset license ambiguity                     | Low        | High   | @pm/legal | Verify sources; document licenses       | Open   |
| R4 | Reliability | Silent mask all-zeros                         | Medium     | Medium | @you      | Add sanity checks + warnings            | Open   |
