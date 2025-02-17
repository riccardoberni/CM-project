%prove fatte con GPT
function W2 = AdaGrad(X, Y, W1, lambda_reg, eta, delta, max_iter, tol)
    % AdaGrad con matrici complete per ottimizzare W2 in un Extreme Learning Machine (ELM)
    % con regolarizzazione L1.
    %
    % Parametri:
    %   X: Matrice di input (n_features, n_samples)
    %   Y: Matrice target (n_outputs, n_samples)
    %   W1: Pesi dello strato nascosto (n_hidden, n_features)
    %   lambda_reg: Coefficiente di regolarizzazione L1
    %   eta: Passo di apprendimento (learning rate)
    %   delta: Termine di stabilizzazione (>= 0)
    %   max_iter: Numero massimo di iterazioni
    %   tol: Tolleranza per il criterio di arresto
    %
    % Ritorna:
    %   W2: Matrice dei pesi di output ottimizzata (n_outputs, n_hidden)

    % Calcola H = sigma(W1 * X) con funzione di attivazione sigmoide
    H = 1 ./ (1 + exp(-W1 * X));  % sigma(W1 * X)

    % Inizializzazione dei pesi W2
    [n_outputs, n_hidden] = size(Y, 1); size(H, 1);
    W2 = zeros(n_outputs, n_hidden);
    
    % Inizializzazione di G (matrice cumulativa dei gradienti)
    G = zeros(n_hidden, n_hidden);

    for t = 1:max_iter
        % Calcola il sottogradiente
        gradient = -2 * (Y - W2 * H) * H' + lambda_reg * sign(W2);
        
        % Aggiornamento della matrice G
        G = G + gradient * gradient';
        S = sqrtm(G);  % Matrice radice quadrata
        
        % Definizione della metrica adattativa
        H_t = delta * eye(n_hidden) + S;
        
        % AdaGrad Update
        W_new = W2 - eta * (H_t \ gradient);  % Riscalato con H_t^{-1}

        % Condizione di arresto
        if norm(W_new - W2, 'fro') < tol
            break;
        end
        
        W2 = W_new;
    end
end
