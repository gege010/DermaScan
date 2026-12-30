# Decisions

In December 2026 every early decision was judged again, against one goal: a skin health platform that is also an honest AI portfolio project. Age was not a reason to replace anything.

| Decision | Verdict | Evidence |
| --- | --- | --- |
| React, Vite and TypeScript for the web app | Keep | 121 kB of JavaScript after compression, 4 runtime packages, no known vulnerabilities |
| Symptom rules in the browser | Keep | Private, instant, and covered by tests. No server has to exist |
| FastAPI for the photo check | Keep | One endpoint with a clear contract, small enough to read in one sitting |
| Sending every photo to the server | Fix | With the model off, the server repeated a check the browser had already done. A private photo left the device and nothing came back |
| TensorFlow for serving | Replace | 1.8 GB installed. ONNX Runtime gives the same output from 74 MB |
| One model for 16 labels, mixing dermatoscope photos, phone photos and skin types | Replace | 93.5% of its phone test photos had a twin in training. See [the original model](../research/original-model) |
| A random split of photos | Replace | On the same data and classifier it overstates balanced accuracy by 7 points, and by 14 for a classifier that only copies the nearest photo |
| Trusting the official test set as it is | Fix | No lesion identifiers are published. A check found 4 of 1,512 test photos with a twin in training, too few to change the result |
| A fixed cut-off of 0.10 for "see a dermatologist" | Replace | Nobody had measured it. The cut-off now comes from validation lesions |
| Shrinking photos by skipping pixels | Replace | Fine structures turned into noise, and large phone photos were treated differently from training photos |
| Symptom rules without marks on palms, soles and nails | Fix | [DermNet](https://dermnetnz.org/topics/acral-lentiginous-melanoma) puts 40 to 60% of melanomas in Asian and African-American patients there |
| Danger signs without a rash after a new medicine | Fix | The [NHS](https://www.nhs.uk/conditions/stevens-johnson-syndrome/) tells people to get emergency help |
| Sending pages without compression, and never caching them | Fix | 415 kB of code on every visit became 154 kB on the first and none after that |
| Unused research scripts next to the app | Remove | Nothing imported them. The training script and notebooks stay in `research/` as evidence |

## Still open

- **Phone photos.** Visitors have phones, not dermatoscopes, so today's model cannot help most of them. Two public datasets fit better: [SCIN](https://github.com/google-research-datasets/scin), with everyday skin complaints and skin tone labels, and [PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2), with phone photos grouped by patient.
- **Skin tone.** HAM10000 comes from Austria and Australia and has no skin tone labels. Performance on Indonesian skin is unknown.
- **Clinical review.** No clinician has reviewed the rules, the guides or the model.
