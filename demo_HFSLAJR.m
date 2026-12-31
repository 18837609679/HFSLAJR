function [feature, obj, scores, A, tree, B] = demo_HFSLAJR(method)
%DEMO_HFSLAJR Rank features on a small, self-contained synthetic hierarchy.
%   demo_HFSLAJR;                 % Ranking only, using base MATLAB
%   demo_HFSLAJR('KNN');          % Also evaluate a classifier
%   [feature,obj,scores,A,tree,B] = demo_HFSLAJR('SVM');
%
%   Choose 'KNN', 'SVM', or 'RF' for classification. This step requires
%   Statistics and Machine Learning Toolbox. The data and settings here
%   illustrate the interface and do not reproduce a published benchmark.

if nargin == 0 || isempty(method)
    method = 'rank';
end
method = validatestring(method, {'rank','KNN','SVM','RF'});

% Row i is [parent of node i, depth of node i]. Node 1 is the root.
% Branch 2 leads to leaves 4 and 5. Branch 3 leads to leaves 6 and 7.
tree = [0 0
        1 1
        1 1
        2 2
        2 2
        3 2
        3 2];

% Each block of four rows contains one example from every leaf.
nTrain = 16;                         % Per leaf
nTest = 6;                           % Per leaf
leaf = repmat((4:7)', nTrain + nTest, 1);
centers = [-1.2 -0.6 -0.8  0.0
           -1.2 -0.6  0.8  0.0
            1.2  0.6  0.0 -0.8
            1.2  0.6  0.0  0.8];

% Columns 1 and 2 separate branches. Columns 3 and 4 distinguish leaves
% within their respective branches. The other columns contain variation
% only. This deterministic construction leaves the global RNG untouched.
t = (1:numel(leaf))';
X = 0.18 * sin(t * (1:8)) + 0.08 * cos(t * ((1:8) + 0.5));
X(:,1:4) = X(:,1:4) + centers(leaf - 3,:);
data = [X leaf];
A = data(1:4*nTrain,:);              % 64 training rows
B = data(4*nTrain+1:end,:);          % 24 held-out rows

param = [0.1 0.1 0.05 0.05];        % [lambda mu alpha beta]
ratio = 0.5;                         % Evaluate with 4 of the 8 features
d = size(X,2);
K = max(1, floor(ratio*d));
fprintf('Synthetic data | %d training rows, %d test rows, %d features.\n', ...
    size(A,1), size(B,1), d);

if strcmp(method,'rank')
    [feature,obj,scores] = Main(A,tree,[],param,ratio);
    assert(isempty(scores), 'Unexpected scores in ranking mode.');
else
    [feature,obj,scores] = Main(A,tree,B,param,ratio,method);
    assert(isequal(size(scores),[5 5]) && all(isfinite(scores(:))), ...
        'Expected five runs with five finite scores each.');
end

% Verify the output structure without assuming a particular tie order.
assert(numel(feature)==5 && numel(obj)==5, 'Expected five initializations.');
for s = 1:numel(feature)
    history = obj{s};
    assert(~isempty(history) && all(isfinite(history(:))), ...
        'Expected a finite objective history.');
    for node = 1:3
        order = feature{s}{node};
        assert(isequal(sort(order(:)), (1:d)'), ...
            'Each internal node should rank all input features exactly once.');
    end
end

fprintf('First run | objective %.6g -> %.6g in %d iterations.\n', ...
    obj{1}(1), obj{1}(end), numel(obj{1})-1);
for node = 1:3
    fprintf('Node %d | first %d feature indices =', node, K);
    fprintf(' %d', feature{1}{node}(1:K));
    fprintf('\n');
end
fprintf('Demo checks passed.\n');
end
