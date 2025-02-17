classdef Optimizer

  properties (Abstract, Constant)
    name
  end

  methods (Abstract)

    Y = optimize(varargin)

  end

end