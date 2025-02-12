%prove fatte con GPT

function W2 = DSG(X, Y, W1, lambda_reg, alpha, max_iter, tol, step_size)
    % Metodo del sottogradiente deflesso per ottimizzare W2 in un Extreme Learning Machine (ELM)
    % con regolarizzazione L1.
    %
    % Parametri:
    %   X: Matrice di input (n_features, n_samples)
    %   Y: Matrice target (n_outputs, n_samples)
    %   W1: Pesi fissi dello strato nascosto (n_hidden, n_features)
    %   lambda_reg: Coefficiente di regolarizzazione L1
    %   alpha: Fattore di deflessione (tra 0 e 1)
    %   max_iter: Numero massimo di iterazioni
    %   tol: Tolleranza per il criterio di arresto
    %   step_size: Ampiezza del passo (learning rate)
    %
    % Ritorna:
    %   W2: Matrice dei pesi di output ottimizzata (n_outputs, n_hidden)

    % Calcola H = sigma(W1 * X) con funzione di attivazione sigmoide
    H = 1 ./ (1 + exp(-W1 * X));  % sigma(W1 * X)

    % Inizializzazione dei pesi W2
    W2 = zeros(size(Y, 1), size(H, 1));
    d_prev = zeros(size(W2));  % Direzione precedente iniziale

    for i = 1:max_iter
        % Calcola il sottogradiente
        gradient = -2 * (Y - W2 * H) * H' + lambda_reg * sign(W2);
        
        % Direzione deflessa
        d = alpha * gradient + (1 - alpha) * d_prev;
        
        % Aggiornamento dei pesi
        W_new = W2 - step_size * d;
        
        % Condizione di arresto
        if norm(W_new - W2, 'fro') < tol
            break;
        end
        
        W2 = W_new;
        d_prev = d;  % Aggiorna la direzione precedente
    end
end