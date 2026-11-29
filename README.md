# DR Screening Assistant

Streamlit front end for the explainable, confidence-aware diabetic retinopathy
grading pipeline trained on APTOS 2019.

## Files

    app.py             the application
    requirements.txt   dependencies
    best.pt            trained checkpoint (download from the Kaggle notebook output)

`best.pt` is not included here. Download it from the committed Kaggle version,
under Output -> out/ckpt/best.pt, and place it next to `app.py`.

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

The app opens at http://localhost:8501

## Who it is for

The main screen is written for a non-technical user: a plain-language result, a
confidence shown as a percentage and in words, and two separate pieces of advice.

Those two are kept apart on purpose. "Can the grade be trusted?" depends only on
the calibrated confidence and says whether a person needs to check the machine's
work - this is what the selective-prediction work measures. "What it means for
the patient" depends only on the grade that was found. A confident reading of a
serious grade still sends the patient to a doctor, and an unsure reading of a
clear retina still needs a human to look at the photo. Merging the two would
hide the automated tier entirely.

The explainability section is on the main screen, not hidden. It shows the
cleaned photo, the Grad-CAM attention map on its own, the two combined, and a
box around the strongest region, with a short guide on how to judge whether the
system looked somewhere sensible. The Explanation Stability Score is shown
underneath in plain words.

Numbers that only a reviewer needs - class probabilities, uncertainty measures,
raw ESS values, model details - sit behind "Show the technical details". Model
settings sit in the sidebar, which is collapsed by default.

## What it does

1. Crops the black border, resizes to 380x380, applies CLAHE to the L channel.
2. Runs 30 Monte Carlo Dropout passes and averages the predicted distribution.
3. Applies temperature scaling with T = 1.2557, fitted on the held-out
   calibration split.
4. Computes Grad-CAM inside 10 stochastic passes and reports the Explanation
   Stability Score across those heatmaps.
5. Routes the case to one of three tiers using the calibrated confidence:

       confidence >= 0.90   automated          96.1% accurate on the test set
       confidence >= 0.70   technician review  81.2% accurate
       below 0.70           specialist review  53.8% accurate

ESS is displayed for transparency only. In our evaluation it did not predict
errors better than confidence alone (AUROC 0.59 against 0.80), so it does not
influence the referral decision.

## Test-set performance

    accuracy      0.8091
    QWK           0.8916
    macro F1      0.6941
    ECE           0.0593 before calibration, 0.0435 after

Research prototype. Not validated for clinical use.
