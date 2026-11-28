# Critical thinking — draft based on this prototype's measured run

**Use this as a study draft, not a script to memorize.** The numbers below are from the generated synthetic dataset and must not be presented as real hiring evidence. Explain the method in your own words and be ready to rerun it.

1. **How would I verify a reported 98% accuracy?** I would inspect class balance, check for duplicate or leaked examples, evaluate on an independent test set, and report precision, recall, F1, confusion matrix, and performance on unseen roles/profiles. In this run, the majority baseline reached 72.22% accuracy while its positive-class F1 was 0. This shows why accuracy alone can be misleading. Our synthetic test is not independent real-world hiring data.

2. **How would I find the root cause of wrong predictions?** I would review false positives and false negatives separately, then check extracted text, detected skills, label rule, and model features. In this run, the selected Logistic Regression model made 30 errors in 180 test examples: 22 false positives and 8 false negatives. The saved `error_analysis.csv` contains cases to inspect. Because the labels are rule-generated, some errors may reflect text patterns the model learned rather than meaningful candidate suitability.

3. **How could I improve without collecting more data?** I would improve normalization and skill synonyms, compare feature settings, tune model parameters and decision thresholds using validation data, and test each change against the same held-out protocol. I would not tune on the final test set. A future improvement is a separate validation split and repeated cross-validation.

4. **How would I handle unseen skills, roles, and profiles?** I would surface unrecognized terms, avoid calling absent text a confirmed mismatch, report the score as uncertain, and test examples from roles not used in training. The current skill explanation uses a fixed vocabulary, so unseen skills may be missed; it needs a maintained taxonomy and human review.

5. **How would I monitor degradation after deployment?** Before any real deployment, I would require representative, consented evaluation data and human oversight. I would track input drift, extraction failures, reviewed outcomes, precision/recall by role and relevant groups, and set thresholds for investigation or rollback. This prototype has no production monitoring and should not make hiring decisions.

6. **Three important limitations and remedies:** (a) labels are synthetic rule-generated, so validate only after obtaining appropriately governed, representative data and expert-reviewed labels; (b) the skill matcher is vocabulary-based, so add synonym/context handling and test unknown terms; (c) PDF text extraction can fail on columns/scans, so show extracted text for review and handle OCR or extraction failure explicitly. The score is not calibrated and must not be interpreted as a probability.
