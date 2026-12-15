function [output] = mySLPtest(mdl,Xtest)
Xtest=[-ones(1,size(Xtest,2));Xtest];
wo=mdl.wo;
output= sign(wo*Xtest);
end
