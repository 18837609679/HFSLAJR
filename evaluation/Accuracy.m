function acc = Accuracy(truth,pred)
% Fraction of exact matches between reference and predicted leaf IDs.
assert(~isempty(truth) && numel(truth)==numel(pred),'Check label counts.')
acc = mean(truth(:)==pred(:));
end
