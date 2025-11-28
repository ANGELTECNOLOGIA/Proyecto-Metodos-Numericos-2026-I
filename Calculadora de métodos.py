import tkinter as tk
from tkinter import messagebox, ttk
import math
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib
matplotlib.use('TkAgg')

class RootFinder:
    @staticmethod
    def bisection_method(func, a, b, tol=1e-6, max_iter=100):
        """
        Método de Bisección para encontrar raíces
        """
        if func(a) * func(b) >= 0:
            raise ValueError("La función debe cambiar de signo en el intervalo [a, b]")
        
        iterations = []
        for i in range(max_iter):
            c = (a + b) / 2
            fc = func(c)
            
            iterations.append({
                'iteracion': i + 1,
                'a': a,
                'b': b,
                'c': c,
                'f(c)': fc,
                'error': abs(b - a) / 2
            })
            
            if abs(fc) < tol or abs(b - a) / 2 < tol:
                return c, iterations
            
            if func(a) * fc < 0:
                b = c
            else:
                a = c
        
        raise ValueError("El método no convergió en el número máximo de iteraciones")

    @staticmethod
    def fixed_point_method(func, g_func, x0, tol=1e-6, max_iter=100):
        """
        Método de Punto Fijo para encontrar raíces
        """
        if not callable(g_func):
            raise ValueError("g(x) debe ser una función válida")
        
        iterations = []
        x_prev = x0
        
        for i in range(max_iter):
            try:
                x_next = g_func(x_prev)
                fx = func(x_next)
                error = abs(x_next - x_prev)
                
                iterations.append({
                    'iteracion': i + 1,
                    'x_actual': x_prev,
                    'x_siguiente': x_next,
                    'f(x)': fx,
                    'error': error
                })
                
                if error < tol:
                    return x_next, iterations
                
                x_prev = x_next
                
            except Exception as e:
                raise ValueError(f"Error en iteración {i+1}: {str(e)}")
        
        raise ValueError("El método no convergió en el número máximo de iteraciones")

    @staticmethod
    def newton_raphson_method(func, deriv_func, x0, tol=1e-6, max_iter=100):
        """
        Método de Newton-Raphson para encontrar raíces
        """
        iterations = []
        x_prev = x0
        
        for i in range(max_iter):
            fx = func(x_prev)
            dfx = deriv_func(x_prev)
            
            if abs(dfx) < 1e-12:
                raise ValueError("Derivada cercana a cero, el método puede divergir")
            
            x_next = x_prev - fx / dfx
            error = abs(x_next - x_prev)
            
            iterations.append({
                'iteracion': i + 1,
                'x_actual': x_prev,
                'x_siguiente': x_next,
                'f(x)': fx,
                'df(x)': dfx,
                'error': error
            })
            
            if error < tol:
                return x_next, iterations
            
            x_prev = x_next
        
        raise ValueError("El método no convergió en el número máximo de iteraciones")

class FunctionEvaluator:
    @staticmethod
    def evaluate_function(expression, x_value):
        """Evalúa una función matemática en un punto x"""
        try:
            if not expression or expression.strip() == "":
                raise ValueError("La función no puede estar vacía")
            
            original_expr = expression
            expr = expression.replace('x', f'({x_value})')
            expr = expr.replace('X', f'({x_value})')
            expr = expr.replace('^', '**')
            expr = expr.replace('sen', 'math.sin')
            expr = expr.replace('sin', 'math.sin')
            expr = expr.replace('cos', 'math.cos')
            expr = expr.replace('tan', 'math.tan')
            expr = expr.replace('ln', 'math.log')
            expr = expr.replace('log', 'math.log10')
            expr = expr.replace('sqrt', 'math.sqrt')
            expr = expr.replace('exp', 'math.exp')
            expr = expr.replace('pi', 'math.pi')
            expr = expr.replace('e', 'math.e')
            
            dangerous_chars = ['import', 'exec', 'eval', 'open', 'file', '__', ';', '\n']
            for dangerous in dangerous_chars:
                if dangerous in expr.lower():
                    raise ValueError(f"Expresión contiene elementos no permitidos: {dangerous}")
            
            allowed_names = {
                'math': math,
                'sin': math.sin,
                'cos': math.cos,
                'tan': math.tan,
                'log': math.log,
                'log10': math.log10,
                'sqrt': math.sqrt,
                'exp': math.exp,
                'pi': math.pi,
                'e': math.e
            }
            
            code = compile(expr, '<string>', 'eval')
            for name in code.co_names:
                if name not in allowed_names:
                    raise ValueError(f"Función no permitida: {name}")
            
            result = eval(code, {"__builtins__": {}}, allowed_names)
            return result
            
        except Exception as e:
            raise ValueError(f"Error al evaluar '{original_expr}': {str(e)}")

class GraphPlotter:
    @staticmethod
    def plot_function_and_root(func_str, root, iterations, method, a=None, b=None):
        """Crea una gráfica de la función y muestra la raíz encontrada"""
        try:
            # Crear figura con dos subplots
            fig = Figure(figsize=(10, 8))
            
            # Subplot 1: Función y raíz
            ax1 = fig.add_subplot(211)
            
            # Determinar rango de x automáticamente
            if a is not None and b is not None:
                x_min, x_max = min(a, b) - 1, max(a, b) + 1
            else:
                # Usar el rango basado en las iteraciones
                if iterations:
                    x_values = [iter_data['x_actual'] for iter_data in iterations]
                    x_min, x_max = min(x_values) - 1, max(x_values) + 1
                else:
                    x_min, x_max = root - 3, root + 3
            
            # Crear puntos para la gráfica
            x_vals = np.linspace(x_min, x_max, 400)
            y_vals = []
            
            for x in x_vals:
                try:
                    y = FunctionEvaluator.evaluate_function(func_str, x)
                    y_vals.append(y)
                except:
                    y_vals.append(np.nan)
            
            y_vals = np.array(y_vals)
            
            # Graficar la función
            ax1.plot(x_vals, y_vals, 'b-', linewidth=2, label=f'f(x) = {func_str}')
            ax1.axhline(y=0, color='k', linestyle='-', alpha=0.3)
            ax1.axvline(x=root, color='r', linestyle='--', alpha=0.7, label=f'Raíz: x = {root:.6f}')
            ax1.plot(root, 0, 'ro', markersize=8, label='Raíz encontrada')
            
            # Graficar iteraciones si es Newton-Raphson o Punto Fijo
            if method in ["Newton-Raphson", "Punto Fijo"] and iterations:
                iter_x = [iter_data['x_actual'] for iter_data in iterations]
                iter_y = [FunctionEvaluator.evaluate_function(func_str, x) for x in iter_x]
                ax1.plot(iter_x, iter_y, 'go-', markersize=4, alpha=0.6, label='Iteraciones')
            
            # Graficar intervalo si es Bisección
            if method == "Bisección" and a is not None and b is not None:
                ax1.axvline(x=a, color='g', linestyle=':', alpha=0.5, label=f'a = {a}')
                ax1.axvline(x=b, color='g', linestyle=':', alpha=0.5, label=f'b = {b}')
                # Graficar puntos a y b
                ax1.plot(a, FunctionEvaluator.evaluate_function(func_str, a), 'gs', markersize=6, alpha=0.7)
                ax1.plot(b, FunctionEvaluator.evaluate_function(func_str, b), 'gs', markersize=6, alpha=0.7)
            
            ax1.set_xlabel('x')
            ax1.set_ylabel('f(x)')
            ax1.set_title(f'Método de {method} - Gráfica de la función')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            # Subplot 2: Convergencia del error
            ax2 = fig.add_subplot(212)
            
            if iterations:
                iter_nums = [iter_data['iteracion'] for iter_data in iterations]
                errors = [iter_data['error'] for iter_data in iterations]
                
                ax2.semilogy(iter_nums, errors, 'ro-', linewidth=2, markersize=6)
                ax2.set_xlabel('Iteración')
                ax2.set_ylabel('Error (escala log)')
                ax2.set_title('Convergencia del Error')
                ax2.grid(True, alpha=0.3)
            
            fig.tight_layout()
            return fig
            
        except Exception as e:
            raise ValueError(f"Error al crear la gráfica: {str(e)}")

class RootCalculatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Calculadora de Raíces - Métodos Iterativos con Gráficas y Tablas")
        self.root.geometry("1000x900")
        
        # Variables
        self.method_var = tk.StringVar(value="Bisección")
        self.function_var = tk.StringVar(value="x^2 - 4")
        self.g_function_var = tk.StringVar(value="")
        self.deriv_var = tk.StringVar(value="2*x")
        self.a_var = tk.StringVar(value="0")
        self.b_var = tk.StringVar(value="3")
        self.x0_var = tk.StringVar(value="1")
        self.tol_var = tk.StringVar(value="0.0001")
        self.max_iter_var = tk.StringVar(value="100")
        
        # Variables para almacenar resultados
        self.current_root = None
        self.current_iterations = None
        self.current_method = None
        
        # Crear interfaz
        self.create_widgets()
    
    def create_widgets(self):
        # Título
        title_label = tk.Label(self.root, text="Calculadora de Raíces con Gráficas y Tablas de Iteraciones", 
                              font=("Arial", 14, "bold"))
        title_label.pack(pady=10)
        
        # Frame principal con paned window
        main_paned = ttk.PanedWindow(self.root, orient=tk.VERTICAL)
        main_paned.pack(fill="both", expand=True, padx=10, pady=5)
        
        # Frame superior para controles
        control_frame = ttk.Frame(main_paned)
        main_paned.add(control_frame, weight=1)
        
        # Frame medio para resultados y tabla
        results_frame = ttk.Frame(main_paned)
        main_paned.add(results_frame, weight=1)
        
        # Frame inferior para gráficas
        graph_frame = ttk.Frame(main_paned)
        main_paned.add(graph_frame, weight=1)
        
        # ===== CONTROLES SUPERIORES =====
        method_frame = ttk.LabelFrame(control_frame, text="Método Iterativo", padding=10)
        method_frame.pack(fill="x", pady=5)
        
        methods = [("Bisección", "Bisección"), 
                  ("Punto Fijo", "Punto Fijo"), 
                  ("Newton-Raphson", "Newton-Raphson")]
        
        for text, method in methods:
            ttk.Radiobutton(method_frame, text=text, variable=self.method_var, 
                           value=method, command=self.update_interface).pack(side="left", padx=10)
        
        # Entrada de función
        func_frame = ttk.LabelFrame(control_frame, text="Función f(x)", padding=10)
        func_frame.pack(fill="x", pady=5)
        
        ttk.Label(func_frame, text="f(x) =").pack(side="left")
        ttk.Entry(func_frame, textvariable=self.function_var, width=40).pack(side="left", padx=5)
        
        # Entrada de función g(x) para punto fijo
        self.g_func_frame = ttk.LabelFrame(control_frame, text="Función g(x) para Punto Fijo", padding=10)
        
        ttk.Label(self.g_func_frame, text="g(x) =").pack(side="left")
        ttk.Entry(self.g_func_frame, textvariable=self.g_function_var, width=40).pack(side="left", padx=5)
        
        # Entrada de derivada para Newton-Raphson
        self.deriv_frame = ttk.LabelFrame(control_frame, text="Derivada f'(x) para Newton-Raphson", padding=10)
        
        ttk.Label(self.deriv_frame, text="f'(x) =").pack(side="left")
        ttk.Entry(self.deriv_frame, textvariable=self.deriv_var, width=40).pack(side="left", padx=5)
        
        # Parámetros
        param_frame = ttk.LabelFrame(control_frame, text="Parámetros", padding=10)
        param_frame.pack(fill="x", pady=5)
        
        # Frame para a y b (Bisección)
        self.ab_frame = ttk.Frame(param_frame)
        self.ab_frame.pack(fill="x", pady=2)
        
        ttk.Label(self.ab_frame, text="a:").pack(side="left")
        ttk.Entry(self.ab_frame, textvariable=self.a_var, width=10).pack(side="left", padx=5)
        ttk.Label(self.ab_frame, text="b:").pack(side="left", padx=(20,0))
        ttk.Entry(self.ab_frame, textvariable=self.b_var, width=10).pack(side="left", padx=5)
        
        # Frame para x0 (Punto Fijo y Newton-Raphson)
        self.x0_frame = ttk.Frame(param_frame)
        
        ttk.Label(self.x0_frame, text="Valor inicial x₀:").pack(side="left")
        ttk.Entry(self.x0_frame, textvariable=self.x0_var, width=10).pack(side="left", padx=5)
        
        # Tolerancia e iteraciones máximas
        tol_iter_frame = ttk.Frame(param_frame)
        tol_iter_frame.pack(fill="x", pady=2)
        
        ttk.Label(tol_iter_frame, text="Tolerancia:").pack(side="left")
        ttk.Entry(tol_iter_frame, textvariable=self.tol_var, width=10).pack(side="left", padx=5)
        
        ttk.Label(tol_iter_frame, text="Iteraciones máx:").pack(side="left", padx=(20,0))
        ttk.Entry(tol_iter_frame, textvariable=self.max_iter_var, width=10).pack(side="left", padx=5)
        
        # Botones
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(fill="x", pady=10)
        
        ttk.Button(button_frame, text="Calcular Raíz", command=self.calculate_root).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Mostrar Gráfica", command=self.show_graph).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Mostrar Tabla", command=self.show_table).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Limpiar Todo", command=self.clear_results).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Ejemplos", command=self.show_examples).pack(side="left", padx=5)
        
        # ===== FRAME MEDIO (Resultados y Tabla) =====
        results_paned = ttk.PanedWindow(results_frame, orient=tk.HORIZONTAL)
        results_paned.pack(fill="both", expand=True)
        
        # Frame para texto de resultados
        text_frame = ttk.LabelFrame(results_paned, text="Resultados", padding=10)
        results_paned.add(text_frame, weight=1)
        
        self.result_text = tk.Text(text_frame, height=12, font=("Consolas", 9), wrap=tk.WORD)
        scrollbar_text = ttk.Scrollbar(text_frame, orient="vertical", command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=scrollbar_text.set)
        
        self.result_text.pack(side="left", fill="both", expand=True)
        scrollbar_text.pack(side="right", fill="y")
        
        # Frame para tabla de iteraciones
        self.table_frame = ttk.LabelFrame(results_paned, text="Tabla de Iteraciones", padding=10)
        results_paned.add(self.table_frame, weight=1)
        
        # Crear Treeview para la tabla
        self.create_iterations_table()
        
        # ===== FRAME INFERIOR (Gráfica) =====
        self.graph_frame = ttk.LabelFrame(graph_frame, text="Gráfica", padding=10)
        self.graph_frame.pack(fill="both", expand=True)
        
        # Inicializar interfaz
        self.update_interface()
    
    def create_iterations_table(self):
        """Crea el Treeview para mostrar la tabla de iteraciones"""
        # Crear frame con scrollbars
        table_container = ttk.Frame(self.table_frame)
        table_container.pack(fill="both", expand=True)
        
        # Scrollbars
        v_scrollbar = ttk.Scrollbar(table_container, orient="vertical")
        h_scrollbar = ttk.Scrollbar(table_container, orient="horizontal")
        
        # Treeview
        self.iterations_tree = ttk.Treeview(table_container, 
                                           yscrollcommand=v_scrollbar.set,
                                           xscrollcommand=h_scrollbar.set)
        
        # Configurar scrollbars
        v_scrollbar.config(command=self.iterations_tree.yview)
        h_scrollbar.config(command=self.iterations_tree.xview)
        
        # Empaquetar
        self.iterations_tree.pack(side="left", fill="both", expand=True)
        v_scrollbar.pack(side="right", fill="y")
        h_scrollbar.pack(side="bottom", fill="x")
    
    def setup_table_columns(self, method):
        """Configura las columnas de la tabla según el método"""
        # Limpiar columnas existentes
        for col in self.iterations_tree['columns']:
            self.iterations_tree.heading(col, text="")
            self.iterations_tree.column(col, width=0)
        
        self.iterations_tree['columns'] = ()
        
        # Definir columnas según el método
        if method == "Bisección":
            columns = ["Iter", "a", "b", "c", "f(c)", "Error"]
            col_widths = [60, 80, 80, 80, 100, 100]
        elif method == "Punto Fijo":
            columns = ["Iter", "x_actual", "x_siguiente", "f(x)", "Error"]
            col_widths = [60, 100, 100, 100, 100]
        elif method == "Newton-Raphson":
            columns = ["Iter", "x_actual", "x_siguiente", "f(x)", "f'(x)", "Error"]
            col_widths = [60, 100, 100, 100, 100, 100]
        
        # Configurar columnas
        self.iterations_tree['columns'] = columns
        self.iterations_tree.column("#0", width=0, stretch=tk.NO)
        
        for col, width in zip(columns, col_widths):
            self.iterations_tree.column(col, anchor="center", width=width)
            self.iterations_tree.heading(col, text=col, anchor="center")
    
    def show_table(self):
        """Muestra la tabla de iteraciones"""
        if not self.current_iterations:
            messagebox.showwarning("Advertencia", "Primero calcula una raíz usando 'Calcular Raíz'")
            return
        
        try:
            # Configurar columnas según el método
            self.setup_table_columns(self.current_method)
            
            # Limpiar tabla anterior
            for item in self.iterations_tree.get_children():
                self.iterations_tree.delete(item)
            
            # Llenar tabla con datos
            for iter_data in self.current_iterations:
                if self.current_method == "Bisección":
                    values = (
                        iter_data['iteracion'],
                        f"{iter_data['a']:.6f}",
                        f"{iter_data['b']:.6f}",
                        f"{iter_data['c']:.6f}",
                        f"{iter_data['f(c)']:.2e}",
                        f"{iter_data['error']:.2e}"
                    )
                elif self.current_method == "Punto Fijo":
                    values = (
                        iter_data['iteracion'],
                        f"{iter_data['x_actual']:.6f}",
                        f"{iter_data['x_siguiente']:.6f}",
                        f"{iter_data['f(x)']:.2e}",
                        f"{iter_data['error']:.2e}"
                    )
                elif self.current_method == "Newton-Raphson":
                    values = (
                        iter_data['iteracion'],
                        f"{iter_data['x_actual']:.6f}",
                        f"{iter_data['x_siguiente']:.6f}",
                        f"{iter_data['f(x)']:.2e}",
                        f"{iter_data['df(x)']:.2e}",
                        f"{iter_data['error']:.2e}"
                    )
                
                self.iterations_tree.insert("", "end", values=values)
            
            # Resaltar la última iteración (solución)
            if self.iterations_tree.get_children():
                last_item = self.iterations_tree.get_children()[-1]
                self.iterations_tree.selection_set(last_item)
                self.iterations_tree.focus(last_item)
                
        except Exception as e:
            messagebox.showerror("Error", f"Error al mostrar tabla: {str(e)}")
    
    def update_interface(self):
        """Actualiza la interfaz según el método seleccionado"""
        method = self.method_var.get()
        
        if method == "Bisección":
            self.ab_frame.pack(fill="x", pady=2)
            self.x0_frame.pack_forget()
            self.g_func_frame.pack_forget()
            self.deriv_frame.pack_forget()
        elif method == "Punto Fijo":
            self.ab_frame.pack_forget()
            self.x0_frame.pack(fill="x", pady=2)
            self.g_func_frame.pack(fill="x", pady=5)
            self.deriv_frame.pack_forget()
        elif method == "Newton-Raphson":
            self.ab_frame.pack_forget()
            self.x0_frame.pack(fill="x", pady=2)
            self.g_func_frame.pack_forget()
            self.deriv_frame.pack(fill="x", pady=5)
    
    def calculate_root(self):
        try:
            # Obtener parámetros
            func_str = self.function_var.get().strip()
            tol = float(self.tol_var.get())
            max_iter = int(self.max_iter_var.get())
            method = self.method_var.get()
            
            # Validaciones
            if method == "Punto Fijo":
                g_func_str = self.g_function_var.get().strip()
                if not g_func_str:
                    raise ValueError("Para Punto Fijo debes ingresar g(x)")
            
            # Crear función lambda
            def f(x):
                return FunctionEvaluator.evaluate_function(func_str, x)
            
            result = None
            iterations = []
            
            if method == "Bisección":
                a = float(self.a_var.get())
                b = float(self.b_var.get())
                result, iterations = RootFinder.bisection_method(f, a, b, tol, max_iter)
                
            elif method == "Punto Fijo":
                x0 = float(self.x0_var.get())
                g_func_str = self.g_function_var.get().strip()
                
                def g(x):
                    return FunctionEvaluator.evaluate_function(g_func_str, x)
                
                result, iterations = RootFinder.fixed_point_method(f, g, x0, tol, max_iter)
                
            elif method == "Newton-Raphson":
                x0 = float(self.x0_var.get())
                deriv_str = self.deriv_var.get().strip()
                
                def df(x):
                    return FunctionEvaluator.evaluate_function(deriv_str, x)
                
                result, iterations = RootFinder.newton_raphson_method(f, df, x0, tol, max_iter)
            
            # Guardar resultados
            self.current_root = result
            self.current_iterations = iterations
            self.current_method = method
            
            # Mostrar resultados
            self.display_results(result, iterations, method)
            
            # Mostrar tabla automáticamente
            self.show_table()
            
        except Exception as e:
            messagebox.showerror("Error", f"Error en el cálculo: {str(e)}")
    
    def display_results(self, root, iterations, method):
        """Muestra los resultados en el área de texto"""
        self.result_text.delete(1.0, tk.END)
        
        # Información general
        self.result_text.insert(tk.END, f"=== MÉTODO DE {method.upper()} ===\n\n")
        self.result_text.insert(tk.END, f"Función: f(x) = {self.function_var.get()}\n")
        
        if method == "Punto Fijo":
            self.result_text.insert(tk.END, f"Función: g(x) = {self.g_function_var.get()}\n")
        elif method == "Newton-Raphson":
            self.result_text.insert(tk.END, f"Derivada: f'(x) = {self.deriv_var.get()}\n")
        
        self.result_text.insert(tk.END, f"Tolerancia: {self.tol_var.get()}\n")
        self.result_text.insert(tk.END, f"Iteraciones máximas: {self.max_iter_var.get()}\n")
        self.result_text.insert(tk.END, f"\n🎯 RAÍZ ENCONTRADA: x = {root:.8f}\n")
        self.result_text.insert(tk.END, f"📊 f({root:.8f}) = {FunctionEvaluator.evaluate_function(self.function_var.get(), root):.2e}\n")
        self.result_text.insert(tk.END, f"🔄 Iteraciones realizadas: {len(iterations)}\n\n")
        
        # Información resumida de convergencia
        if iterations:
            error_final = iterations[-1]['error']
            self.result_text.insert(tk.END, f"📉 Error final: {error_final:.2e}\n")
            
            # Verificar convergencia
            if error_final < float(self.tol_var.get()):
                self.result_text.insert(tk.END, "✅ CONVERGENCIA EXITOSA\n", "success")
            else:
                self.result_text.insert(tk.END, "⚠️ CONVERGENCIA INCOMPLETA\n", "warning")
        
        # Configurar tags para colores
        self.result_text.tag_configure("success", foreground="green", font=("Consolas", 9, "bold"))
        self.result_text.tag_configure("warning", foreground="orange", font=("Consolas", 9, "bold"))
    
    def show_graph(self):
        """Muestra la gráfica de la función y la raíz encontrada"""
        if self.current_root is None:
            messagebox.showwarning("Advertencia", "Primero calcula una raíz usando 'Calcular Raíz'")
            return
        
        try:
            # Limpiar frame de gráfica anterior
            for widget in self.graph_frame.winfo_children():
                widget.destroy()
            
            # Obtener parámetros para la gráfica
            a = float(self.a_var.get()) if self.a_var.get() else None
            b = float(self.b_var.get()) if self.b_var.get() else None
            
            # Crear nueva gráfica
            fig = GraphPlotter.plot_function_and_root(
                self.function_var.get(),
                self.current_root,
                self.current_iterations,
                self.current_method,
                a, b
            )
            
            # Integrar gráfica en Tkinter
            canvas = FigureCanvasTkAgg(fig, self.graph_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            
            # Agregar toolbar básica
            toolbar = tk.Frame(self.graph_frame)
            toolbar.pack(fill="x")
            
            ttk.Button(toolbar, text="Guardar Gráfica", 
                      command=lambda: self.save_graph(fig)).pack(side="left", padx=5)
            
        except Exception as e:
            messagebox.showerror("Error", f"Error al mostrar gráfica: {str(e)}")
    
    def save_graph(self, fig):
        """Guarda la gráfica como imagen"""
        try:
            from tkinter import filedialog
            filename = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"), ("All files", "*.*")]
            )
            if filename:
                fig.savefig(filename, dpi=300, bbox_inches='tight')
                messagebox.showinfo("Éxito", f"Gráfica guardada como: {filename}")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo guardar la gráfica: {str(e)}")
    
    def clear_results(self):
        """Limpia todos los resultados, tabla y gráficas"""
        self.result_text.delete(1.0, tk.END)
        self.current_root = None
        self.current_iterations = None
        self.current_method = None
        
        # Limpiar tabla
        for item in self.iterations_tree.get_children():
            self.iterations_tree.delete(item)
        
        # Limpiar gráfica
        for widget in self.graph_frame.winfo_children():
            widget.destroy()
    
    def show_examples(self):
        """Muestra ejemplos predefinidos"""
        examples = {
            "Bisección": {
                "function": "x^2 - 2*x - 3",
                "a": "2", "b": "4",
                "description": "Raíz de x² - 2x - 3 = 0 en [2,4] (raíz ≈ 3)"
            },
            "Punto Fijo": {
                "function": "x^2 - 2*x - 3",
                "g_function": "sqrt(2*x + 3)",
                "x0": "2",
                "description": "Raíz de x² - 2x - 3 = 0 con g(x)=√(2x+3)"
            },
            "Newton-Raphson": {
                "function": "x^2 - 2*x - 3",
                "deriv": "2*x - 2",
                "x0": "2",
                "description": "Raíz de x² - 2x - 3 = 0"
            }
        }
        
        method = self.method_var.get()
        if method in examples:
            example = examples[method]
            self.function_var.set(example["function"])
            
            if method == "Bisección":
                self.a_var.set(example["a"])
                self.b_var.set(example["b"])
            elif method == "Punto Fijo":
                self.g_function_var.set(example["g_function"])
                self.x0_var.set(example["x0"])
            elif method == "Newton-Raphson":
                self.deriv_var.set(example["deriv"])
                self.x0_var.set(example["x0"])
            
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, f"Ejemplo cargado: {example['description']}\n")
            self.result_text.insert(tk.END, "Haz clic en 'Calcular Raíz' para ejecutar.\n")

# Ejecutar la aplicación
if __name__ == "__main__":
    try:
        import matplotlib.pyplot as plt
        root = tk.Tk()
        app = RootCalculatorApp(root)
        root.mainloop()
    except ImportError:
        print("Error: Necesitas instalar matplotlib para usar las gráficas")
        print("Ejecuta: pip install matplotlib")