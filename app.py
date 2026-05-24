import os
import re
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Safe evaluation helper to prevent execution of arbitrary code 
# while supporting standard numpy math functions.
def evaluate_model(x, beta, expression):
    safe_dict = {
        'np': np,
        'x': x,
        'beta': beta,
        'Math': np
    }
    clean_expr = expression.replace('Math.', 'np.')
    return eval(clean_expr, {"__builtins__": None}, safe_dict)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/calculate', methods=['POST'])
def calculate():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'status': 'error', 'message': 'No input data provided.'})

        expression = data.get('expression', '').strip()
        
        try:
            x_data = np.array([float(x.strip()) for x in data.get('x_data', '').split(',') if x.strip()])
            y_data = np.array([float(y.strip()) for y in data.get('y_data', '').split(',') if y.strip()])
            initial_beta = np.array([float(b.strip()) for b in data.get('initial_beta', '').split(',') if b.strip()])
        except ValueError:
            return jsonify({'status': 'error', 'message': 'Invalid numerical formatting in arrays. Use commas to separate numbers.'})

        if len(x_data) != len(y_data):
            return jsonify({'status': 'error', 'message': 'Dimension mismatch: X and Y arrays must be of identical length.'})
        
        if len(x_data) < len(initial_beta):
            return jsonify({'status': 'error', 'message': 'Overdetermined system issue: Data points count must be >= parameter coefficients count.'})

        max_iterations = 20
        tolerance = 1e-6
        beta = initial_beta.copy().astype(float)
        history = []
        
        num_params = len(beta)
        num_points = len(x_data)

        for i in range(max_iterations):
            try:
                y_pred = evaluate_model(x_data, beta, expression)
                residuals = y_data - y_pred
            except Exception as e:
                return jsonify({'status': 'error', 'message': f'Mathematical evaluation error in model: {str(e)}'})

            sse = float(np.sum(residuals ** 2))
            
            history.append({
                'iteration': i,
                'beta': beta.tolist(),
                'sse': sse
            })

            # Formulate the Jacobian Matrix (J) manually
            J = np.zeros((num_points, num_params))
            h = 1e-5
            
            for j in range(num_params):
                beta_plus = beta.copy()
                beta_plus[j] += h
                try:
                    y_pred_plus = evaluate_model(x_data, beta_plus, expression)
                    gradient = (y_pred_plus - y_pred) / h
                    J[:, j] = -gradient  
                except Exception as e:
                    return jsonify({'status': 'error', 'message': f'Error computing derivative steps: {str(e)}'})

            # Setup Normal Equations
            JT_J = np.dot(J.T, J)
            JT_r = np.dot(J.T, residuals)

            # --- KINI ANG FIX ARON DILI NA MAG-CRASH KUNG SINGULAR O BAD INITIAL GUESS ---
            # 1. Levenberg-Marquardt Damping Component (Regularization)
            # Magdugang og gamay nga kantidad sa diagonal aron maseguro nga invertible ang matrix
            damping = 1e-4
            JT_J_regulated = JT_J + damping * np.eye(num_params)

            # 2. Robust Linear Solver (np.linalg.lstsq imbis nga np.linalg.solve)
            # Kini mo-calculate gihapon og tubag bisan kung near-singular ang matrix
            try:
                delta, _, _, _ = np.linalg.lstsq(JT_J_regulated, JT_r, rcond=None)
            except np.linalg.LinAlgError:
                return jsonify({'status': 'error', 'message': 'Linear solver failed to converge. Please check your model formula structure.'})
            # ----------------------------------------------------------------------------

            # Update Beta values
            beta += delta

            # Convergence Check criteria
            if np.linalg.norm(delta) < tolerance:
                try:
                    final_pred = evaluate_model(x_data, beta, expression)
                    final_sse = float(np.sum((y_data - final_pred) ** 2))
                    history.append({
                        'iteration': i + 1,
                        'beta': beta.tolist(),
                        'sse': final_sse
                    })
                except:
                    pass
                break

        return jsonify({
            'status': 'success',
            'final_beta': beta.tolist(),
            'history': history
        })

    except Exception as general_err:
        return jsonify({'status': 'error', 'message': f'Unexpected Execution Failure: {str(general_err)}'})

if __name__ == '__main__':
    app.run(debug=True)