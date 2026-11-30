# Superhero Intelligence System — Results and answers

## Section 2 · Data preparation

| file | rows | columns | cells_missing | duplicate_name_rows | alignment_good | alignment_bad | alignment_neutral | alignment_blank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train.csv | 1158 | 83 | 7356 | 0 | 641 | 358 | 93 | 66 |
| test.csv | 290 | 83 | 2072 | 0 | 154 | 91 | 31 | 14 |

**T1a — Shape of each raw file.** train.csv has 1158 rows and test.csv 290, both with 83 columns; neither file repeats a name. Only the six score columns (inputs), alignment (target) and name (label) are used from here on.

| column | dtype_train | dtype_test | missing_train | missing_test | used_in_models |
| --- | --- | --- | --- | --- | --- |
| name | str | str | 0 | 0 | label only |
| real_name | str | str | 113 | 35 | not used |
| full_name | str | str | 384 | 110 | not used |
| overall_score | str | str | 0 | 0 | not used |
| history_text | str | str | 72 | 17 | not used |
| powers_text | str | str | 291 | 75 | not used |
| intelligence_score | int64 | int64 | 0 | 0 | input |
| strength_score | int64 | int64 | 0 | 0 | input |
| speed_score | int64 | int64 | 0 | 0 | input |
| durability_score | int64 | int64 | 0 | 0 | input |
| power_score | int64 | int64 | 0 | 0 | input |
| combat_score | int64 | int64 | 0 | 0 | input |
| superpowers | str | str | 0 | 0 | not used |
| alter_egos | str | str | 0 | 0 | not used |
| aliases | str | str | 0 | 0 | not used |
| place_of_birth | str | str | 529 | 131 | not used |
| first_appearance | str | str | 158 | 43 | not used |
| creator | str | str | 106 | 31 | not used |
| alignment | str | str | 66 | 14 | target |
| occupation | str | str | 351 | 83 | not used |
| base | str | str | 466 | 112 | not used |
| teams | str | str | 0 | 0 | not used |
| relatives | str | str | 446 | 124 | not used |
| gender | str | str | 111 | 32 | not used |
| type_race | str | str | 322 | 83 | not used |
| height | str | str | 0 | 0 | not used |
| weight | str | str | 0 | 0 | not used |
| eye_color | str | str | 206 | 56 | not used |
| hair_color | str | str | 201 | 48 | not used |
| skin_color | str | str | 1018 | 257 | not used |
| img | str | str | 66 | 21 | not used |
| has_electrokinesis | float64 | float64 | 49 | 16 | not used |
| has_energy_constructs | float64 | float64 | 49 | 16 | not used |
| has_mind_control_resistance | float64 | float64 | 49 | 16 | not used |
| has_matter_manipulation | float64 | float64 | 49 | 16 | not used |
| has_telepathy_resistance | float64 | float64 | 49 | 16 | not used |
| has_mind_control | float64 | float64 | 49 | 16 | not used |
| has_enhanced_hearing | float64 | float64 | 49 | 16 | not used |
| has_dimensional_travel | float64 | float64 | 49 | 16 | not used |
| has_element_control | float64 | float64 | 49 | 16 | not used |
| has_size_changing | float64 | float64 | 49 | 16 | not used |
| has_fire_resistance | float64 | float64 | 49 | 16 | not used |
| has_fire_control | float64 | float64 | 49 | 16 | not used |
| has_dexterity | float64 | float64 | 49 | 16 | not used |
| has_reality_warping | float64 | float64 | 49 | 16 | not used |
| has_illusions | float64 | float64 | 49 | 16 | not used |
| has_energy_beams | float64 | float64 | 49 | 16 | not used |
| has_peak_human_condition | float64 | float64 | 49 | 16 | not used |
| has_shapeshifting | float64 | float64 | 49 | 16 | not used |
| has_heat_resistance | float64 | float64 | 49 | 16 | not used |
| has_jump | float64 | float64 | 49 | 16 | not used |
| has_self-sustenance | float64 | float64 | 49 | 16 | not used |
| has_energy_absorption | float64 | float64 | 49 | 16 | not used |
| has_cold_resistance | float64 | float64 | 49 | 16 | not used |
| has_magic | float64 | float64 | 49 | 16 | not used |
| has_telekinesis | float64 | float64 | 49 | 16 | not used |
| has_toxin_and_disease_resistance | float64 | float64 | 49 | 16 | not used |
| has_telepathy | float64 | float64 | 49 | 16 | not used |
| has_regeneration | float64 | float64 | 49 | 16 | not used |
| has_immortality | float64 | float64 | 49 | 16 | not used |
| has_teleportation | float64 | float64 | 49 | 16 | not used |
| has_force_fields | float64 | float64 | 49 | 16 | not used |
| has_energy_manipulation | float64 | float64 | 49 | 16 | not used |
| has_endurance | float64 | float64 | 49 | 16 | not used |
| has_longevity | float64 | float64 | 49 | 16 | not used |
| has_weapon-based_powers | float64 | float64 | 49 | 16 | not used |
| has_energy_blasts | float64 | float64 | 49 | 16 | not used |
| has_enhanced_senses | float64 | float64 | 49 | 16 | not used |
| has_invulnerability | float64 | float64 | 49 | 16 | not used |
| has_stealth | float64 | float64 | 49 | 16 | not used |
| has_marksmanship | float64 | float64 | 49 | 16 | not used |
| has_flight | float64 | float64 | 49 | 16 | not used |
| has_accelerated_healing | float64 | float64 | 49 | 16 | not used |
| has_weapons_master | float64 | float64 | 49 | 16 | not used |
| has_intelligence | float64 | float64 | 49 | 16 | not used |
| has_reflexes | float64 | float64 | 49 | 16 | not used |
| has_super_speed | float64 | float64 | 49 | 16 | not used |
| has_durability | float64 | float64 | 49 | 16 | not used |
| has_stamina | float64 | float64 | 49 | 16 | not used |
| has_agility | float64 | float64 | 49 | 16 | not used |
| has_super_strength | float64 | float64 | 49 | 16 | not used |
| id | int64 | int64 | 0 | 0 | not used |
| prompt | str | str | 0 | 0 | not used |

**T1b — Data type and missing count of every column.** The six score columns are int64 with 0 missing values, but alignment is blank in 66 train and 14 test rows. Most other columns have gaps too, but they are not used.

| score column | train 0 -> NaN | train blank -> NaN | test 0 -> NaN | test blank -> NaN |
| --- | --- | --- | --- | --- |
| intelligence_score | 85 | 0 | 20 | 0 |
| strength_score | 91 | 0 | 22 | 0 |
| speed_score | 86 | 0 | 20 | 0 |
| durability_score | 87 | 0 | 20 | 0 |
| power_score | 57 | 0 | 14 | 0 |
| combat_score | 85 | 0 | 20 | 0 |

**T1c — How many 0s and blanks became NaN in each score column (step 3).** There are no blank scores, so every unknown score is a 0: between 57 and 91 zeros per column in train.csv (strength has the most). Treating these 0s as 'unknown' rather than 'no ability' stops them from pulling the models toward zero.

| step | train.csv | test.csv |
| --- | --- | --- |
| Loaded | 1158 | 290 |
| After step 2 (duplicates) | 1158 | 290 |
| After step 4 (weak rows) | 1072 | 270 |
| Clean Set A | 1072 | not used |
| Clean Set B | 916 | 225 |

**T2 — Rows after each cleaning step.** No rows were lost to duplicates; step 4 removed 86 train and 20 test characters. Clean Set A keeps 1072 train characters for clustering, and Clean Set B keeps 916 train and 225 test Good/Bad characters for Tasks 1 and 3.

| removed by | train.csv | test.csv |
| --- | --- | --- |
| Step 2: same name twice in the file | 0 | 0 |
| Step 2: name also in test.csv (removed from train.csv) | 0 | 0 |
| Step 4: 3 or more scores missing | 86 | 20 |
| Clean Set B: alignment Neutral | 93 | 31 |
| Clean Set B: alignment blank | 63 | 14 |

**T2b — Why rows were removed.** Building Clean Set B removed 93 Neutral and 63 blank-alignment rows from train.csv (156 in total) and 31 Neutral and 14 blank rows from test.csv (45). No name appeared twice in a file or in both files, so step 2 removed nothing.

## Section 3 · Task 1 · Classification

![G1](G1_class_counts.png)

**G1 — Good and Bad counts in Clean Set B.** Heroes outnumber villains in both files (64.2% vs 35.8% in train.csv, 60.9% vs 39.1% in test.csv). The imbalance is similar in both files, and it is why Macro-F1, not accuracy, is the main metric: always guessing Hero already scores about 61% accuracy on test.

| file | class | count | percent |
| --- | --- | --- | --- |
| train.csv | Good (Hero, 0) | 588 | 64.2 |
| train.csv | Bad (Villain, 1) | 328 | 35.8 |
| test.csv | Good (Hero, 0) | 137 | 60.9 |
| test.csv | Bad (Villain, 1) | 88 | 39.1 |

**T3 — Class counts and % in each file.** train.csv has 588 heroes and 328 villains; test.csv has 137 and 88. The villain share differs by only 3.3 points between the files, so test.csv is a fair check of what the models learned from train.csv.

| model | best settings | combinations searched | best CV macro-F1 (5-fold) |
| --- | --- | --- | --- |
| Decision Tree | max_depth=5, min_samples_leaf=10 | 15 | 0.5405 |
| KNN | n_neighbors=9, weights=uniform | 12 | 0.5145 |

**T4 — Best settings from 5-fold stratified CV on train.csv.** Decision Tree: max_depth=5, min_samples_leaf=10 (CV macro-F1 0.540); KNN: n_neighbors=9, weights=uniform (CV macro-F1 0.514). Decision Tree scored higher in CV; both CV scores are only a little above 0.5, a first sign that the six scores separate heroes from villains weakly.

| Model | Train Macro-F1 | Accuracy | Precision Hero | Recall Hero | F1 Hero | Precision Villain | Recall Villain | F1 Villain | Macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 0.391 | 0.6089 | 0.6089 | 1 | 0.7569 | 0 | 0 | 0 | 0.3785 |
| Decision Tree | 0.5628 | 0.56 | 0.5941 | 0.8759 | 0.708 | 0.2609 | 0.0682 | 0.1081 | 0.408 |
| KNN | 0.6011 | 0.5956 | 0.6237 | 0.8467 | 0.7183 | 0.4615 | 0.2045 | 0.2835 | 0.5009 |

**T5 — Task 1 results (test.csv, except the Train column).** KNN has the highest test Macro-F1 (0.501). Every model finds heroes far more easily than villains: the best Villain recall is only 0.204, against Hero recall of 0.847 or more.

![G2](G2_dt_confusion_matrix.png)

**G2 — Confusion matrix, Decision Tree (test.csv).** It labels 120 of 137 heroes correctly but catches only 6 of 88 villains; the other 82 villains are called heroes. The model leans heavily toward the majority class, Hero.

![G3](G3_knn_confusion_matrix.png)

**G3 — Confusion matrix, KNN (test.csv).** It labels 116 of 137 heroes correctly but catches only 18 of 88 villains; the other 70 villains are called heroes. The model leans heavily toward the majority class, Hero.

![G4](G4_classification_comparison.png)

**G4 — Accuracy, macro-precision, macro-recall and Macro-F1 of the three Task 1 models on test.csv.** The Baseline's accuracy (0.609) is as high as the real models' because it always says Hero, but its macro scores are the lowest; KNN is best on Macro-F1.

**Q1. Which model wins by the rules?** **KNN** wins with test Macro-F1 **0.501**, against 0.408 for the Decision Tree. The gap (0.093) is larger than 0.01, so no tie-break is needed. It also has the higher Villain recall (0.204 vs 0.068). It is useful by the rules because its test Macro-F1 is higher than the Baseline's (0.379).

**Q2. Did both models beat the Baseline?** Yes. Baseline test Macro-F1 = 0.379 (it always predicts Hero, so its Villain F1 is 0). Decision Tree 0.408 (+0.029, beats it); KNN 0.501 (+0.122, beats it). The Decision Tree's margin is small (0.029); in accuracy it is actually below the Baseline (0.560 vs 0.609), so its gain comes only from catching a few villains.

**Q3. Which class is harder to predict?** **Villain (Bad)** is much harder. From G2, the Decision Tree finds 6 of 88 villains (recall 0.068) but 120 of 137 heroes (recall 0.876). From G3, KNN finds 18 of 88 villains (recall 0.205) and 116 of 137 heroes (recall 0.847). Villain F1 is 0.108 and 0.283, against Hero F1 of 0.708 and 0.718. Villains are the minority class, and their score profiles overlap heavily with heroes' (see T8), so most villains end up in the FN cell.

**Q4. Does either model overfit?** Using the rule train Macro-F1 − test Macro-F1 > 0.10: Decision Tree: 0.5628 − 0.4080 = **0.1548** → overfits; KNN: 0.6011 − 0.5009 = **0.1003** → overfits. Decision Tree clearly overfits: it fits train.csv much better than it generalises. KNN is only just over the limit (0.1003), so its overfitting is borderline. 

## Section 4 · Task 2 · Clustering

![G5](G5_elbow_curve.png)

**G5 — Elbow curve.** Inertia falls from 4154 at k=2 to 2254 at k=8, and each extra cluster helps a little less (15.1% drop going to k=3, 5.4% going to k=8). The curve bends only gently (most around k=5) and has no sharp elbow, so it does not point to one clear k.

![G6](G6_silhouette_curve.png)

**G6 — Silhouette score for k = 2 to 8.** The highest score is at k=2 (0.307), so k=2 is the final k. That value is in the 'weak' band, so the groups exist but overlap.

| Algorithm | k | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ | Wins (of 3) |
| --- | --- | --- | --- | --- | --- |
| K-Means | 2 | 0.307 | 1.274 | 586.8 | 3 |
| Agglomerative | 2 | 0.2779 | 1.29 | 460.9 | 0 |
| ARI between the two | 2 | 0.4834 |  |  |  |

**T6 — Clustering metrics on the scaled data (k=2).** K-Means wins 3 of 3 metrics (Silhouette 0.307 vs 0.278, Davies–Bouldin 1.274 vs 1.290, Calinski–Harabasz 586.8 vs 460.9, K-Means first). ARI = 0.483, which is moderate agreement between the two algorithms.

![G7](G7_dendrogram.png)

**G7 — Ward dendrogram (last 30 merges).** The merge that would join the final 2 groups happens at height 62.2, well above the merge below it (33.9), so the dashed cut at 48.1 gives 2 groups. This large jump agrees with the Silhouette choice of k=2.

![G8](G8_kmeans_pca.png)

**G8 — K-Means clusters on the first two principal components** (49.9% + 18.9% = 68.8% of the variance). The clusters separate mainly along PC1 and touch in the middle (Cluster 1: 579, Cluster 2: 493), which fits the weak Silhouette score.

![G9](G9_agglomerative_pca.png)

**G9 — Agglomerative clusters on the first two principal components** (49.9% + 18.9% = 68.8% of the variance). The clusters separate mainly along PC1 and touch in the middle (Cluster 1: 738, Cluster 2: 334), which fits the weak Silhouette score.

![G10](G10_kmeans_profiles.png)

**G10 — Average score of each K-Means cluster on the original 0–100 scale.** The clusters differ most on strength (gap 49 points) and durability (43) and least on intelligence (2), so physical power, not intelligence, is what splits the characters.

![G11](G11_agglomerative_profiles.png)

**G11 — Average score of each Agglomerative cluster on the original 0–100 scale.** The clusters differ most on strength (gap 60 points) and durability (42) and least on intelligence (1), so physical power, not intelligence, is what splits the characters.

| Cluster | Size | INT | STR | SPD | DUR | POW | COM | Avg of 6 | Name we give |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 579 | 84.5 | 20.5 | 33.1 | 40.8 | 53.9 | 67.4 | 50 | Lower-powered: brains & combat |
| 2 | 493 | 86.3 | 69.5 | 71.1 | 83.5 | 93.3 | 81.6 | 80.9 | High-powered: strength & toughness |

**T7 (K-Means) — Cluster profiles with the names we give.** Sizes [579, 493]; clusters are numbered by the average of the six scores (lowest = Cluster 1). Each name gives the power tier and the two scores where the cluster stands out most compared with the others.

| Cluster | Size | INT | STR | SPD | DUR | POW | COM | Avg of 6 | Name we give |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 738 | 85.7 | 24.4 | 40.1 | 47.5 | 61.6 | 70.2 | 54.9 | Lower-powered: brains & combat |
| 2 | 334 | 84.5 | 84.3 | 73.7 | 89.1 | 95 | 82.1 | 84.8 | High-powered: strength & toughness |

**T7 (Agglomerative) — Cluster profiles with the names we give.** Sizes [738, 334]; clusters are numbered by the average of the six scores (lowest = Cluster 1). Each name gives the power tier and the two scores where the cluster stands out most compared with the others.

| Algorithm | Cluster | Name | Size | % Good | % Bad | % Neutral | % Blank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K-Means | 1 | Lower-powered: brains & combat | 579 | 60.6 | 27.3 | 6.4 | 5.7 |
| K-Means | 2 | High-powered: strength & toughness | 493 | 48.1 | 34.5 | 11.4 | 6.1 |
| Agglomerative | 1 | Lower-powered: brains & combat | 738 | 59.9 | 27.4 | 6.9 | 5.8 |
| Agglomerative | 2 | High-powered: strength & toughness | 334 | 43.7 | 37.7 | 12.6 | 6 |

**T8 — Alignment mix in each cluster (%), looked at only after clustering.** Good is the largest group in every cluster; the Bad share ranges from 27.3% to 37.7%. No cluster is mostly villains, so ability scores alone do not group villains together.

**Q5. Which k did you choose? What does the Elbow say?** We chose **k = 2** because it has the highest Silhouette score (0.307; next best k=4 with 0.240). The Elbow curve (G5) falls smoothly: the drop in inertia shrinks from 15.1% (k=2→3) to 5.4% (k=7→8) with only a gentle bend, largest around k=5. There is no sharp elbow, so it does not clearly support any one k; as the brief says, it does not change the Silhouette-based choice of k=2.

**Q6. Did the two algorithms find similar groups?** Partly. ARI = **0.483**, which is **moderate agreement**; 84.8% of characters get the same cluster number from both. In both profiles (G10, G11) the highest cluster (Cluster 2) is clearly higher on strength, speed, durability, power, combat, while intelligence is about the same across clusters. The difference is where the line is drawn: K-Means splits the characters [579, 493], while Agglomerative puts many more in the lower cluster ([738, 334]). Its higher cluster is smaller but more extreme (strength 84 vs 70 for K-Means). So they find the same low-power vs high-power split, with different boundaries.

**Q7. Which grouping is better separated, and which is easier to interpret?** **K-Means is better separated**: it wins 3 of 3 metrics in T6. **K-Means is slightly easier to interpret**: its clusters differ more on 5 of the 6 scores (speed 38 vs 34, durability 43 vs 42, power 39 vs 33, combat 14 vs 12); Agglomerative only shows a bigger gap on strength (60 vs 49), giving an average gap of 30.8 points per score against 30.2. The difference is small, but K-Means also has more balanced cluster sizes, so its two profiles read as a clean 'lower-powered vs high-powered' contrast. K-Means is the better choice on both counts.

**Q8. Describe each cluster in plain words. Is any cluster mostly villains?**

- **K-Means, Cluster 1 – "Lower-powered: brains & combat"** (579 characters, average 50): below them on strength (21), speed (33), durability (41), power (54), combat (67); about the same on intelligence (84). Alignment: 61% Good, 27% Bad, 6% Neutral, 6% blank.
- **K-Means, Cluster 2 – "High-powered: strength & toughness"** (493 characters, average 81): above the other cluster(s) on strength (70), speed (71), durability (83), power (93), combat (82); about the same on intelligence (86). Alignment: 48% Good, 34% Bad, 11% Neutral, 6% blank.
- **Agglomerative, Cluster 1 – "Lower-powered: brains & combat"** (738 characters, average 55): below them on strength (24), speed (40), durability (47), power (62), combat (70); about the same on intelligence (86). Alignment: 60% Good, 27% Bad, 7% Neutral, 6% blank.
- **Agglomerative, Cluster 2 – "High-powered: strength & toughness"** (334 characters, average 85): above the other cluster(s) on strength (84), speed (74), durability (89), power (95), combat (82); about the same on intelligence (84). Alignment: 44% Good, 38% Bad, 13% Neutral, 6% blank.

**No cluster is mostly villains.** In plain words, the lower cluster holds skilled, mostly human-level characters who rely on intelligence and fighting skill, and the higher cluster holds the super-powered heavyweights. Villains are a little more common among the heavyweights (up to 38% Bad in Agglomerative Cluster 2), but Good is the largest group everywhere, so ability scores describe how powerful a character is, not whose side they are on.

## Section 5 · Task 3 · Neural networks

![G12](G12_architectures.png)

**G12 — Architectures of the two networks.** Network A has one hidden layer of 8 ReLU nodes (65 trainable parameters); Network B has two hidden layers of 16 and 8 ReLU nodes (257 parameters). Both take the same 6 inputs and output P(Villain) through one sigmoid node.

| Network | Hidden layers | Output | Trainable parameters | Loss | Optimizer | Batch size | Max epochs | Early stopping | Epochs run | Best epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Network A | 8 (ReLU) | 1 (sigmoid) | 65 | binary_crossentropy | Adam (lr = 0.001) | 32 | 200 | val_loss, patience 15, restore best | 166 | 151 |
| Network B | 16 (ReLU) → 8 (ReLU) | 1 (sigmoid) | 257 | binary_crossentropy | Adam (lr = 0.001) | 32 | 200 | val_loss, patience 15, restore best | 72 | 57 |

**T9 — Network settings and best epoch.** Everything except the hidden layers is identical. Early stopping ended Network A after 166 epochs (best epoch 151) and Network B after 72 epochs (best epoch 57); the best weights were restored.

![G13](G13_network_a_loss.png)

**G13 — Training and validation loss, Network A.** Validation loss falls from 0.838 to its lowest value 0.621 at epoch 151 (dashed line). The two lines stay close together with no clear rise in validation loss, so the network is not overfitting. Both losses stay near 0.652, the loss of always predicting the villain rate, so the network learns only a little from the six scores.

![G14](G14_network_b_loss.png)

**G14 — Training and validation loss, Network B.** Validation loss falls from 0.715 to its lowest value 0.633 at epoch 57 (dashed line). After that, training loss keeps falling while validation loss rises by 0.002, a mild sign of overfitting that early stopping cuts off. Both losses stay near 0.652, the loss of always predicting the villain rate, so the network learns only a little from the six scores.

| Network | Split | Accuracy | Macro-F1 | Log loss |
| --- | --- | --- | --- | --- |
| Network A | train (n=732) | 0.653 | 0.4944 | — |
| Network A | validation (n=184) | 0.6359 | 0.46 | 0.6208 |
| Network A | test (n=225) | 0.6178 | 0.4549 | 0.6816 |
| Network B | train (n=732) | 0.6612 | 0.4852 | — |
| Network B | validation (n=184) | 0.625 | 0.4223 | 0.6332 |
| Network B | test (n=225) | 0.6 | 0.4214 | 0.6747 |

**T10 — Network results on train (80% fit part), validation (20%) and test.csv.** Train → test Macro-F1: Network A 0.494 → 0.455 (gap 0.040); Network B 0.485 → 0.421 (gap 0.064). Both gaps are below the 0.10 overfitting limit, and the scores on all three splits are low, which points to too little signal rather than overfitting.

| Network | Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- | --- |
| Network A | Hero (0) | 0.6209 | 0.9562 | 0.7529 | 137 |
| Network A | Villain (1) | 0.5714 | 0.0909 | 0.1569 | 88 |
| Network B | Hero (0) | 0.6103 | 0.9489 | 0.7429 | 137 |
| Network B | Villain (1) | 0.4167 | 0.0568 | 0.1 | 88 |

**T10b — Per-class precision, recall and F1 on test.csv.** Villain recall is only 0.091 for Network A and 0.057 for Network B, against Hero recall of 0.956 and 0.949: both networks predict Hero for almost everyone.

![G15](G15_nn_confusion_matrices.png)

**G15 — Confusion matrices of the two networks on test.csv.** Network A predicts Villain for only 14 characters and catches 8 of 88 villains; Network B predicts Villain 12 times and catches 5. Almost all villains are called heroes.

| Rank | Model | Test accuracy | Test Macro-F1 | Villain recall | Beats baseline? |
| --- | --- | --- | --- | --- | --- |
| 1 | KNN | 0.5956 | 0.5009 | 0.2045 | yes |
| 2 | Network A | 0.6178 | 0.4549 | 0.0909 | yes |
| 3 | Network B | 0.6 | 0.4214 | 0.0568 | yes |
| 4 | Decision Tree | 0.56 | 0.408 | 0.0682 | yes |
| 5 | Baseline | 0.6089 | 0.3785 | 0 | — |

**T11 — Final ranking of all five models on test.csv.** KNN ranks first (Macro-F1 0.501, Villain recall 0.204); 4 of the 4 trained models beat the Baseline on Macro-F1.

![G16](G16_final_comparison.png)

**G16 — Test accuracy and Macro-F1 of all five models.** Accuracy is bunched between 0.560 and 0.618 (the Baseline gets 0.609 by always saying Hero), while Macro-F1 separates the models, with KNN clearly highest.

**Q9. Did Network B beat A by at least 0.01 Macro-F1? Why or why not?** **No.** Network B's test Macro-F1 is 0.421 vs 0.455 for Network A (-0.033), so we cannot say the deeper network improved results. The six scores carry only a weak hero/villain signal (the best CV Macro-F1 of any Task 1 model is 0.540), so extra capacity has little real pattern to learn. Network B has 257 parameters for only 732 training rows, so it starts fitting noise sooner: its validation loss bottoms out at epoch 57 and then rises while training loss keeps falling (G14). A bigger model only helps when there is more structure in the data to capture.

**Q10. Do the loss curves show over- or underfitting? Which epoch was best?** **Network A:** best epoch **151** (validation loss 0.621, training ran 166 epochs). Training and validation loss fall together and stay close, so there is no overfitting. Its train–test Macro-F1 gap is 0.040 (below the 0.10 limit). **Network B:** best epoch **57** (validation loss 0.633, training ran 72 epochs). After the best epoch, validation loss rises by 0.002 while training loss keeps falling, which is the start of overfitting; early stopping restored the epoch-57 weights. Its train–test Macro-F1 gap is 0.064 (below the 0.10 limit). Both networks also show **underfitting**: their best validation losses (0.621 and 0.633) stay close to 0.652, the loss of simply predicting the villain rate for everyone, and both lines flatten at a high level. The six scores do not contain enough signal for these networks to separate the classes well.

**Q11. Did either network beat the Decision Tree and KNN?** On test Macro-F1: Decision Tree 0.408, KNN 0.501. Network A (0.455) beats Decision Tree; Network B (0.421) beats Decision Tree. Neither network beats KNN, which stays first overall. Network B's lead over the Decision Tree is under 0.02, which is small for a test set of 225 characters. The networks also have the lowest Villain recall of the trained models (0.091 and 0.057 vs 0.204 for KNN). Note that they learned from only 80% of train.csv (732 rows) while the Decision Tree and KNN used all of it.

**Q12. Two limitations of this dataset or experiment.**

1. **The six ability scores carry little hero/villain signal.** Alignment is a story choice, not a power level: heroes and villains have very similar score profiles (T8 shows no cluster is mostly villains), so even the best model reaches only 0.501 test Macro-F1. The imbalance (about 64% Good) makes it worse, and class weights or resampling were not allowed, so every model leans toward predicting Hero and Villain recall stays low.
2. **The test set is small and the data is partly guessed.** test.csv has only 225 Good/Bad characters (88 villains), so one more or fewer villain caught changes Villain recall by 1.1 points; differences of 0.01–0.03 Macro-F1 between models may be noise. On top of that, 491 zero scores in train.csv were treated as unknown and filled with medians, which pulls those characters toward the average.
3. **The comparison is not perfectly even.** The networks learned from 80% of train.csv while the Decision Tree and KNN used all of it, and the networks were trained once with one seed, so small run-to-run changes could reorder close models.
