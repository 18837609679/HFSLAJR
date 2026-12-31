function pred = topDown(X,Y,tree,feature,K,query,method,seed)
% Learn local classifiers and route each query from the root to a leaf.
state = rng;
restore = onCleanup(@() rng(state));
rng(seed,'twister')
nodes = find(~cellfun(@isempty,Y));
model = cell(size(Y));
for i = nodes
    y = Y{i};
    classes = unique(y);
    if isscalar(classes)
        model{i} = classes;
        continue
    end
    x = X{i}(:,feature{i}(1:K));
    switch upper(method)
        case 'SVM'
            learner = templateSVM('KernelFunction','linear','BoxConstraint',1, ...
                'KernelScale','auto','Standardize',true);
            model{i} = fitcecoc(x,y,'Learners',learner,'ClassNames',classes);
        case 'KNN'
            model{i} = fitcknn(x,y,'NumNeighbors',5,'Distance','euclidean', ...
                'Standardize',true,'DistanceWeight','equal','BreakTies','smallest');
        case 'RF'
            learner = templateTree('MinLeafSize',1,'NumVariablesToSample', ...
                max(1,floor(sqrt(K))),'Reproducible',true);
            model{i} = fitcensemble(x,y,'Method','Bag','NumLearningCycles',100, ...
                'Learners',learner,'ClassNames',classes);
        otherwise
            error('Choose SVM, KNN or RF.')
    end
end

pred = repmat(find(tree(:,1)==0),size(query,1),1);
[~,order] = sort(tree(nodes,2));
for i = nodes(order)
    rows = pred==i;
    if ~any(rows), continue; end
    if isnumeric(model{i})
        pred(rows) = model{i};
    else
        pred(rows) = predict(model{i},query(rows,feature{i}(1:K)));
    end
end
assert(~any(ismember(pred,tree(:,1))),'Prediction stopped before a leaf.')
end
