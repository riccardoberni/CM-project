function params = extract_params(filename)
% extractParams Legge i parametri da un file e restituisce una struct
%   params = extractParams('params.txt')

    if nargin < 1
        filename = 'M1_params.txt';
    end

    % Apri il file
    fid = fopen(filename, 'r');
    if fid == -1
        error('Impossibile aprire il file %s', filename);
    end

    % Inizializza la struct
    params = struct();

    % Leggi riga per riga
    while ~feof(fid)
        line = strtrim(fgetl(fid));
        if isempty(line) || startsWith(line, '#')
            continue;
        end

        tokens = regexp(line, '(\w+)\s*=\s*(-?\d*\.?\d+(?:[eE][-+]?\d+)?)', 'tokens');
        if ~isempty(tokens)
            key = tokens{1}{1};
            value = str2double(tokens{1}{2});
            params.(key) = value;
        end
    end

    fclose(fid);

    %save('params.mat', 'params');
end
