# HFSLAJR

MATLAB implementation for the paper **HFSLAJR: Hierarchical Feature Selection Driven by Label Augmentation and Discriminative-Structural Joint Regularization**.

HFSLAJR ranks features separately at each internal node of a class hierarchy.
For classification, a sample starts at the root and follows the predictions of
local classifiers until it reaches a leaf. Each classifier uses the features
selected at its own node.

## Quick start

1. Extract the ZIP file.
2. Open MATLAB and set the **Current Folder** to the extracted `HFSLAJR`
   directory containing `Main.m` and `demo_HFSLAJR.m`.
3. Run the following command in the Command Window.

```matlab
demo_HFSLAJR;
```

The demo generates all inputs in memory. It prints the first run's initial
and final objective values, the iteration count, and the four highest-ranked
feature indices at each internal node. A successful run ends with
`Demo checks passed.` The checks cover the output structure and finite
objective values.

**Requirements.** The experiments used MATLAB R2024a. The ranking example
uses base MATLAB. To evaluate classifiers, install Statistics and Machine
Learning Toolbox. No external dataset or manual path setup is needed for
the demo.

### Optional classification

To rank features and evaluate a five-nearest-neighbor classifier on the
held-out examples, run the following command.

```matlab
[feature, obj, scores, A, tree, B] = demo_HFSLAJR('KNN');
```

Replace `'KNN'` with `'SVM'` or `'RF'` to use a different classifier.
The demo checks that the score matrix contains five finite metrics for
each of the five runs. The last three outputs expose the training matrix,
hierarchy, and test matrix so that you can inspect their layout.

## Synthetic example

The demo creates a deterministic hierarchy with three internal nodes and
four leaf classes. The numbers in the diagram are node IDs.

```text
          1
        /   \
       2     3
      / \   / \
     4   5 6   7
```

Each leaf contributes 16 training samples and 6 test samples. Each sample
has eight features. Columns 1 and 2 distinguish the two branches. Columns
3 and 4 distinguish leaves within the left and right branches, respectively.
The remaining columns add variation. The classifier uses the top four
features at each internal node.

The scores from this example describe the synthetic data only.

## Using your own data

The public entry point is `Main.m`. Use finite real numeric matrices and
keep the same feature order in the training and test sets.

| Input | Layout | Synthetic example size |
| --- | --- | --- |
| `A` | Training samples, one per row. The last column holds the leaf ID. | 64 by 9 |
| `tree` | One row per node. Row `i` holds `[parentID, depth]` for node `i`. | 7 by 2 |
| `B` | Test samples in the same format as `A`. Pass `[]` to skip classification. | 24 by 9 |

Node IDs are one-based row indices into `tree`. Exactly one node must have
parent ID 0 and depth 0. Each other node must be one level deeper than its
parent. Every sample label must identify a leaf. Every test label must also
occur in the training set. For the example above, the rows of `tree` are
`[0 0; 1 1; 1 1; 2 2; 2 2; 3 2; 3 2]`.

### Example with the DD protein dataset

For the **DD protein dataset**, each row represents one protein. Use the
protein features as predictors and put its leaf node ID in the last column.
Use the DD class hierarchy for `tree`. The matrix sizes above apply only to
the synthetic example.

The following example assumes that you have prepared the three matrices
in the format above and saved them in a local file called `DD_prepared.mat`.
Use your own filename if it differs.

```matlab
dd = load('DD_prepared.mat', 'A', 'tree', 'B');

% Rank features on the training set.
param = [0.1 0.1 0.05 0.05];    % Illustrative settings
ratio = 0.5;
[feature, obj] = Main(dd.A, dd.tree, [], param, ratio);

% Inspect the top-ranked columns at the root for the first run.
root = find(dd.tree(:,1) == 0);
K = max(1, floor(ratio * (size(dd.A,2) - 1)));
selected = feature{1}{root}(1:K);
disp(selected)
```

To evaluate a linear SVM on the held-out DD samples, run the following
command in the same workspace with Statistics and Machine Learning Toolbox.

```matlab
[feature, obj, scores] = Main(dd.A, dd.tree, dd.B, param, ratio, 'SVM');
```

## Configuration

The reported search range for the regularization coefficients was
**0.01 to 100** (`10^-2` to `10^2`). Each call to `Main` evaluates one
coefficient vector. Choose the coefficients using training or validation
data before evaluating a held-out test set. The values in the demo are
illustrative.

| Argument | Meaning | Default in `Main.m` |
| --- | --- | --- |
| `param` | Four coefficients in the order `[lambda mu alpha beta]` | `[1 1 1 1]` |
| `ratio` | Fraction of features used at each node during classification, in `(0, 1]` | `0.2` |
| `method` | Classifier, one of `'SVM'`, `'KNN'`, or `'RF'` | `'SVM'` |

- `lambda > 0` controls row sparsity in the feature weights.
- `mu >= 0` weights the penalty based on squared local feature correlations.
- `alpha >= 0` controls alignment with the leading direction of the parent node.
- `beta >= 0` penalizes overlap between sibling weight matrices.

For `d` input features, the classifier uses `max(1, floor(ratio*d))` columns
at each node. The returned rankings always contain all `d` indices.
`Main.m` uses seeds 1 through 5 with a maximum of 20 optimization iterations
per seed. The five runs use the same input split.

## Reading the outputs

- `feature{s}{i}` lists feature column indices in descending order of
  importance for run `s` at node `i`. Leaf entries are empty.
- `obj{s}` contains the initial objective followed by the value after each
  accepted iteration. Its length can differ across runs.
- `scores` is empty for ranking alone. With test data, it has one row per
  seed and five columns in the order below. MATLAB also displays the mean
  and sample standard deviation across runs.

| Column | Metric | Preferred direction |
| --- | --- | --- |
| 1 | Exact leaf accuracy (%) | Higher |
| 2 | Hierarchical F1 (%) | Higher |
| 3 | Lowest-common-ancestor F1 (%) | Higher |
| 4 | Mean tree-induced error (number of edges) | Lower |
| 5 | Macro F1 (%) | Higher |

## File guide

| File or directory | Purpose |
| --- | --- |
| `demo_HFSLAJR.m` | Synthetic data, example calls, and output checks |
| `Main.m` | Entry point for ranking and optional evaluation |
| `HFSLAJR.m` | Joint optimization and feature ranking |
| `function/nodeData.m` | Local training data and child labels for each node |
| `function/hfsObjective.m` | Objective and gradient calculations |
| `evaluation/topDown.m` | Local classifiers and top-down prediction |
| `evaluation/` | Metric functions for accuracy, HierF, FLCA, TIE, and Macro F1 |
