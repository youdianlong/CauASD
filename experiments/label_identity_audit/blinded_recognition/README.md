# Blinded action recognition at sf = 2.0

Two annotators independently classified the transformed clips from the 50 NTU-60 and
30 NTU-120 source sequences in the paired audit at factor 2.0. Each saw only the
transformed skeleton, in a shuffled order with neutral filenames. The original
motion and its label were hidden. For each clip, annotators selected one of the
five (NTU-60) or ten (NTU-120) unseen action classes in its split, or chose
“Uncertain.” All clips were scored, and neither annotator selected “Uncertain.”

| Dataset | Annotator 1 | Annotator 2 | Mean accuracy | Same response |
| --- | ---: | ---: | ---: | ---: |
| NTU-60 | 44/50 (88.00%) | 45/50 (90.00%) | 89.00% | 45/50 (90.00%) |
| NTU-120 | 25/30 (83.33%) | 26/30 (86.67%) | 85.00% | 23/30 (76.67%) |

[annotations.csv](annotations.csv) records one row per clip. The ground truth
and responses use zero-based class IDs, and agreement counts equal action
choices, including when both choices are wrong. Mean accuracy averages the
two annotators' accuracies within each dataset. The result applies to the
audited clips at factor 2.0. An unwarped-only blind condition would be needed
to measure a change in recognizability relative to the original input.

The dataset and source pair ID link each row to the original pair in
[NTU-60](../ntu60/pair_key.csv) or [NTU-120](../ntu120/pair_key.csv).
To reproduce the blind stimuli from the paired videos, take the right half
of the frame and remove its top 54 pixels, keeping the playback rate.
Use the neutral clip filename in the CSV. Candidate classes are the unique
action classes in that split in the paired audit.
