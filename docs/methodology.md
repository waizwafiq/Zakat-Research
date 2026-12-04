# Methodology notes

The clusters produced here feed into decisions about zakat eligibility. A wrong grouping can leave out a deserving household or send funds to the wrong kind of support, so the aim is fairness (*'adl*) in distribution as much as statistical fit. The workflow uses methods suited to binary checklist data, keeps borderline households visible, and profiles the results against the Maqasid Syariah so each group can be read in terms of the support it needs.

## 1. Data

The survey file (`data/raw/DATA MPI SPSS.sav`) has 400 households: 200 urban (*Bandar*) and 200 rural (*Luar Bandar*), recorded in `BLB`, plus a household ID (`R`). Each household has 20 binary deprivation indicators, where 1 means deprived.

| Domain | Deprived if |
| --- | --- |
| Income | Average monthly household income is below the poverty line income (PGK) |
| Living conditions | Dwelling is dilapidated; more than 2 members per room; toilet is not a flush toilet; no waste collection; no member uses private or public transport; household cannot afford to rent or own a home |
| Connectivity | No fixed-line or mobile phone; no internet access; no access to public ICT facilities |
| Education | All members aged 17–60 have under 11 years of schooling; children aged 6–16 not in school |
| Basic needs and health | Fewer than three meals a day; no treated piped water at home or public standpipe; health facility more than 3 km away with no mobile clinic |
| Maqasid Syariah | Preservation of religion (*agama*), intellect (*akal*), life (*nyawa*), lineage (*keturunan*) and property (*harta*) |

The schooling indicator for members aged 17–60 has the same value for every household in this sample, so it carries no information for clustering.

## 2. Representation

Each household is kept as a vector of deprivations instead of being reduced to a single poverty score at the start. Two households can have the same number of deprivations and very different needs. If one goes without three meals a day and the other has no phone, their totals match, but for zakat they are different cases. Summing or averaging the indicators early hides that difference.

## 3. Similarity

Distances between households use the Jaccard distance. It ignores 0–0 matches, where neither household is deprived on an indicator, and counts only the indicators on which at least one of them is deprived. With simple matching, two households with no deprivations at all would be a perfect match, and the non-poor would dominate the structure. Jaccard groups households by the deprivations they share.

## 4. Clustering models

### Latent class analysis (LCA)

LCA assumes an unobserved class explains the pattern of indicators, with indicators independent within a class. It works like a diagnosis: the class is not observed directly, only its symptoms. Its main advantage here is that every household gets a probability of belonging to each class instead of a hard label. A household with, say, a 45% probability of being in the most deprived class is a borderline case to review rather than exclude. The number of classes is chosen by BIC.

### K-Modes

K-Modes partitions households around cluster modes, the most common value of each indicator, using Jaccard distance. K-Means is not suitable: its cluster centres are averages, and an average of 0/1 indicators, such as half a toilet, does not describe any household. A mode does, so each cluster centre reads as an archetype, for example urban households where children are out of school.

### Hierarchical clustering

Agglomerative clustering on the Jaccard distance matrix gives a third view. Agreement between the methods is measured with the adjusted Rand index and normalised mutual information.

## 5. Profiling against the Maqasid Syariah

Each cluster is described by:

- **Item response probabilities**: the share of households in the cluster that are deprived on each indicator, P(deprived | cluster).
- **Relative risk ratios**: that share divided by the share in the whole sample. Values above 1 mark the deprivations that define the cluster.

Reading these against the Maqasid dimensions points to the type of assistance:

- Clusters deprived mainly in life (*nyawa*) and property (*harta*) need cash assistance and health support.
- Clusters deprived mainly in intellect (*akal*) and lineage (*keturunan*) need education support, such as scholarships or vocational training. Cash alone will not change their position.

Matching the assistance to the type of deprivation serves the longer-term aim of zakat, moving households from recipients (*mustahiq*) towards payers (*muzakki*).

## 6. Validation

- **Stability**: clusters are refitted on bootstrap resamples and compared with the original labels using the adjusted Rand index.
- **External validity**: clusters are cross-tabulated against a known grouping, such as the urban/rural stratum, with a chi-square test, Cramér's V and normalised mutual information.

## Design choices

| Choice | Reason |
| --- | --- |
| Binary deprivation vectors | A single score hides which deprivations a household has. |
| Jaccard distance | Households are grouped by the deprivations they share. |
| Latent class analysis | Membership probabilities make borderline households visible. |
| K-Modes rather than K-Means | Cluster centres are 0/1 patterns that describe a household. |
| Maqasid profiling | Links each group to the type of zakat assistance it needs. |
