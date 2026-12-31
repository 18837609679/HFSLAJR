function score = HierF(truth,pred,tree)
% Hierarchical F1. Each path includes the root and the leaf itself.
assert(~isempty(truth) && numel(truth)==numel(pred),'Check label counts.')
n = size(tree,1);
paths = false(n,n);
[~,order] = sort(tree(:,2));
for node = order'
    p = tree(node,1);
    if p>0, paths(node,:) = paths(p,:); end
    paths(node,node) = true;
end

actual = paths(truth(:),:);
estimated = paths(pred(:),:);
common = sum(actual & estimated,2);
PH = common./sum(estimated,2);
RH = common./sum(actual,2);
F = 2*PH.*RH./(PH+RH);
score = mean(F);
end
