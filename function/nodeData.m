function [X,Y] = nodeData(data,tree)
% Local targets are direct child IDs. Keep the original IDs on observed paths.
assert(~isempty(data) && size(data,2)>1 && all(isfinite(data),'all'),'Invalid data matrix.')
assert(size(tree,2)==2 && all(isfinite(tree),'all'),'Invalid tree matrix.')
parent = tree(:,1);
depth = tree(:,2);
n = numel(parent);
root = find(parent==0);
v = find(parent~=0);
assert(isscalar(root) && depth(root)==0 && ~isempty(v) && ...
    all(ismember(parent(v),1:n)) && all(depth(v)==depth(parent(v))+1), ...
    'Expected one rooted tree with consistent depths.')
label = data(:,end);
leaves = setdiff(1:n,parent);
assert(all(ismember(label,leaves)),'Training labels must be leaf node IDs.')

X = cell(1,n);
Y = cell(1,n);
for i = unique(parent(v))'
    Y{i} = zeros(size(label));
end
for leaf = unique(label)'
    rows = label==leaf;
    child = leaf;
    while parent(child)>0
        i = parent(child);
        Y{i}(rows) = child;
        child = i;
    end
end
for i = unique(parent(v))'
    rows = Y{i}>0;
    X{i} = data(rows,1:end-1);
    Y{i} = Y{i}(rows);
end
end
