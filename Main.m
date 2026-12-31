function [feature,obj,scores] = Main(A,tree,B,param,ratio,method)
% Main(A,tree) ranks features. Main(A,tree,B) also evaluates them.
% A and B: [features, leafID]. Each tree row is [parentID, depth].
% feature{s}{i} ranks the columns at node i for run s.
here = fileparts(mfilename('fullpath'));
oldPath = path;
restore = onCleanup(@() path(oldPath));
addpath(fullfile(here,'function'),fullfile(here,'evaluation'))

if nargin<3, B = []; end
if nargin<4, param = [1 1 1 1]; end     % example [lambda mu alpha beta]
if nargin<5, ratio = 0.2; end
if nargin<6, method = 'SVM'; end        % 'SVM', 'KNN' or 'RF'
T = 20;
seeds = 1:5;

tree = double(tree);
[X,Y] = nodeData(double(A),tree);
assert(numel(param)==4 && ratio>0 && ratio<=1,'Check the coefficients and ratio.')
K = max(1,floor(ratio*(size(A,2)-1)));
feature = cell(numel(seeds),1);
obj = cell(size(feature));
scores = zeros(numel(seeds),5);
if ~isempty(B)
    B = double(B);
    assert(size(A,2)==size(B,2) && all(ismember(B(:,end),A(:,end))), ...
        'Check feature dimensions and leaf IDs.')
end

for s = 1:numel(seeds)
    [feature{s},obj{s}] = HFSLAJR(X,Y,tree,param(1),param(2),param(3),param(4),T,seeds(s));
    if ~isempty(B)
        pred = topDown(X,Y,tree,feature{s},K,B(:,1:end-1),method,seeds(s));
        truth = B(:,end);
        scores(s,:) = [100*Accuracy(truth,pred), 100*HierF(truth,pred,tree), ...
                       100*FLCA(truth,pred,tree), TIE(truth,pred,tree), ...
                       100*MacroF1(truth,pred)];
    end
end
if isempty(B)
    scores = [];
else
    disp(array2table([mean(scores,1); std(scores,0,1)],'RowNames',{'Mean','SD'}, ...
        'VariableNames',{'Acc_pct','HierF_pct','FLCA_pct','TIE','MacroF1_pct'}))
end
end
