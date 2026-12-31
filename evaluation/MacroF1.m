function score = MacroF1(truth,pred)
% Give equal weight to each leaf class present in the reference labels.
assert(~isempty(truth) && numel(truth)==numel(pred),'Check label counts.')
truth = truth(:);
pred = pred(:);
classes = unique(truth);
F = zeros(numel(classes),1);
for i = 1:numel(classes)
    actual = truth==classes(i);
    estimated = pred==classes(i);
    TP = sum(actual & estimated);
    FP = sum(~actual & estimated);
    FN = sum(actual & ~estimated);
    F(i) = 2*TP/(2*TP+FP+FN);
end
score = mean(F);
end
