function [score,edges] = TIE(truth,pred,tree)
% Average tree-induced error and the edge count for each sample.
assert(~isempty(truth) && numel(truth)==numel(pred),'Check label counts.')
parent = double(tree(:,1));
depth = double(tree(:,2));
a = double(truth(:));
b = double(pred(:));
totalDepth = depth(a)+depth(b);

% Ascend from the deeper level until both nodes reach their common ancestor.
for level = max(depth):-1:1
    different = a~=b;
    moveA = different & depth(a)==level;
    moveB = different & depth(b)==level;
    a(moveA) = parent(a(moveA));
    b(moveB) = parent(b(moveB));
end
edges = totalDepth-2*depth(a);
score = mean(edges);
end
