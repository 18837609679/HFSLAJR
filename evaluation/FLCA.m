function score = FLCA(truth,pred,tree)
% Lowest-common-ancestor F1 for single-label classification on a tree.
% Apply the formula to each sample before averaging.
[~,edges] = TIE(truth,pred,tree);
F = 2./(2+edges);
score = mean(F);
end
