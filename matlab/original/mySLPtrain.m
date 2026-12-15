function [mdl] = mySLPtrain(Xtrain,Ytrain)
Xtrain=[-ones(1,size(Xtrain,2));Xtrain];
X= Xtrain;
% X= (Xtrain);
d= Ytrain;
% d= weight.*Ytrain;
Rx= X*X'; % autocorrelation
Rdx= (d)*X'; % cross corrlation

wo=  Rdx* inv(Rx);

mdl.wo=wo;


end
