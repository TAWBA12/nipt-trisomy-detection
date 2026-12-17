"""
Trisomy Detection GUI Application
A modern interface for analyzing genomic data and detecting chromosomal abnormalities.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import os
from scipy import stats
from datetime import datetime

class TrisomyDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Trisomy Detection System")
        self.root.geometry("1200x800")
        self.root.configure(bg='#1a1a2e')
        
        # Model path
        self.model_path = 'trisomy_detection_model.joblib'
        self.model = None
        self.patient_data = None
        self.results_df = None
        
        # Load model
        self.load_model()
        
        # Setup registrations directory
        self.registration_dir = os.path.join(os.getcwd(), 'registrations')
        os.makedirs(self.registration_dir, exist_ok=True)
        
        # Setup UI
        self.setup_styles()
        self.create_ui()
        
    def setup_styles(self):
        """Configure modern dark theme styles"""
        self.colors = {
            'bg_dark': '#1a1a2e',
            'bg_medium': '#16213e',
            'bg_light': '#0f3460',
            'accent': '#e94560',
            'accent_light': '#ff6b6b',
            'text': '#eaeaea',
            'text_dim': '#a0a0a0',
            'success': '#4ecca3',
            'warning': '#ffc107'
        }
        
        style = ttk.Style()
        style.theme_use('clam')
        
        style.configure('TFrame', background=self.colors['bg_dark'])
        style.configure('Card.TFrame', background=self.colors['bg_medium'])
        style.configure('TLabel', background=self.colors['bg_dark'], 
                       foreground=self.colors['text'], font=('Segoe UI', 11))
        style.configure('Title.TLabel', font=('Segoe UI', 24, 'bold'),
                       foreground=self.colors['accent'])
        style.configure('Subtitle.TLabel', font=('Segoe UI', 14),
                       foreground=self.colors['text_dim'])
        style.configure('Status.TLabel', font=('Segoe UI', 12),
                       foreground=self.colors['success'])
        style.configure('TButton', font=('Segoe UI', 11, 'bold'),
                       padding=(20, 10))
        
    def create_ui(self):
        """Build the main user interface"""
        # Main container
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Header
        header_frame = ttk.Frame(main_frame)
        header_frame.pack(fill='x', pady=(0, 20))
        
        title_label = ttk.Label(header_frame, text="🧬 Trisomy Detection System",
                               style='Title.TLabel')
        title_label.pack(side='left')
        
        subtitle = ttk.Label(header_frame, 
                            text="Powered by Gradient Boosting Anomaly Detection",
                            style='Subtitle.TLabel')
        subtitle.pack(side='left', padx=20)
        
        # Model status
        self.model_status = ttk.Label(header_frame, 
                                      text="● Model Loaded" if self.model else "○ No Model",
                                      style='Status.TLabel')
        self.model_status.pack(side='right')
        
        # Content area (two columns)
        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill='both', expand=True)
        
        # Left panel - Controls
        left_panel = ttk.Frame(content_frame, style='Card.TFrame')
        left_panel.pack(side='left', fill='y', padx=(0, 10))
        
        self.create_control_panel(left_panel)
        
        # Right panel - Results
        right_panel = ttk.Frame(content_frame)
        right_panel.pack(side='right', fill='both', expand=True)
        
        self.create_results_panel(right_panel)
        
    def create_control_panel(self, parent):
        """Create the control panel with buttons and info"""
        # Title
        ttk.Label(parent, text="Control Panel", 
                 font=('Segoe UI', 16, 'bold'),
                 foreground=self.colors['text'],
                 background=self.colors['bg_medium']).pack(pady=20, padx=20)
        
        # Load file button
        load_btn = tk.Button(parent, text="📁 Load Patient File",
                            command=self.load_patient_file,
                            font=('Segoe UI', 12, 'bold'),
                            bg=self.colors['bg_light'],
                            fg=self.colors['text'],
                            activebackground=self.colors['accent'],
                            activeforeground='white',
                            relief='flat',
                            padx=30, pady=15,
                            cursor='hand2')
        load_btn.pack(pady=10, padx=20, fill='x')
        
        # File info
        self.file_label = ttk.Label(parent, text="No file loaded",
                                   foreground=self.colors['text_dim'],
                                   background=self.colors['bg_medium'],
                                   wraplength=200)
        self.file_label.pack(pady=5, padx=20)
        
        # Analyze button
        analyze_btn = tk.Button(parent, text="🔬 Analyze for Trisomy",
                               command=self.analyze_data,
                               font=('Segoe UI', 12, 'bold'),
                               bg=self.colors['accent'],
                               fg='white',
                               activebackground=self.colors['accent_light'],
                               activeforeground='white',
                               relief='flat',
                               padx=30, pady=15,
                               cursor='hand2')
        analyze_btn.pack(pady=20, padx=20, fill='x')
        
        # Separator
        ttk.Separator(parent, orient='horizontal').pack(fill='x', pady=20, padx=20)
        
        # Results summary
        ttk.Label(parent, text="Detection Summary",
                 font=('Segoe UI', 14, 'bold'),
                 foreground=self.colors['text'],
                 background=self.colors['bg_medium']).pack(pady=10, padx=20)
        
        self.summary_frame = ttk.Frame(parent, style='Card.TFrame')
        self.summary_frame.pack(fill='x', padx=20, pady=10)
        
        self.summary_label = ttk.Label(self.summary_frame, 
                                       text="Awaiting analysis...",
                                       foreground=self.colors['text_dim'],
                                       background=self.colors['bg_medium'],
                                       wraplength=200)
        self.summary_label.pack(pady=10, padx=10)
        
        # Export button
        export_btn = tk.Button(parent, text="💾 Export Results",
                              command=self.export_results,
                              font=('Segoe UI', 11),
                              bg=self.colors['bg_light'],
                              fg=self.colors['text'],
                              activebackground=self.colors['success'],
                              relief='flat',
                              padx=20, pady=10,
                              cursor='hand2')
        export_btn.pack(pady=10, padx=20, fill='x')
        
        # Save Graphs button
        save_graphs_btn = tk.Button(parent, text="📊 Save Graphs",
                                  command=self.save_graphs,
                                  font=('Segoe UI', 11),
                                  bg=self.colors['bg_light'],
                                  fg=self.colors['text'],
                                  activebackground=self.colors['success'],
                                  relief='flat',
                                  padx=20, pady=10,
                                  cursor='hand2')
        save_graphs_btn.pack(pady=5, padx=20, fill='x')
        
    def create_results_panel(self, parent):
        """Create the results visualization panel"""
        # Notebook for tabs
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill='both', expand=True)
        
        # Tab 1: Chart
        chart_frame = ttk.Frame(self.notebook)
        self.notebook.add(chart_frame, text='   📊 Anomaly Chart   ')
        
        self.fig = Figure(figsize=(8, 6), facecolor=self.colors['bg_dark'])
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor(self.colors['bg_medium'])
        self.ax.tick_params(colors=self.colors['text'])
        self.ax.spines['bottom'].set_color(self.colors['text_dim'])
        self.ax.spines['left'].set_color(self.colors['text_dim'])
        self.ax.spines['top'].set_visible(False)
        self.ax.spines['right'].set_visible(False)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Tab 2: Probability Chart
        prob_frame = ttk.Frame(self.notebook)
        self.notebook.add(prob_frame, text='   🎯 Probability Chart   ')
        
        self.prob_fig = Figure(figsize=(8, 6), facecolor=self.colors['bg_dark'])
        self.prob_ax = self.prob_fig.add_subplot(111)
        self.prob_ax.set_facecolor(self.colors['bg_medium'])
        self.prob_ax.tick_params(colors=self.colors['text'])
        self.prob_ax.spines['bottom'].set_color(self.colors['text_dim'])
        self.prob_ax.spines['left'].set_color(self.colors['text_dim'])
        self.prob_ax.spines['top'].set_visible(False)
        self.prob_ax.spines['right'].set_visible(False)
        
        self.prob_canvas = FigureCanvasTkAgg(self.prob_fig, master=prob_frame)
        self.prob_canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Tab 3: Overall Patient Risk
        overall_frame = ttk.Frame(self.notebook)
        self.notebook.add(overall_frame, text='   🧬 Overall Risk   ')
        
        self.overall_fig = Figure(figsize=(8, 6), facecolor=self.colors['bg_dark'])
        self.overall_ax = self.overall_fig.add_subplot(111)
        self.overall_ax.set_facecolor(self.colors['bg_dark'])
        
        self.overall_canvas = FigureCanvasTkAgg(self.overall_fig, master=overall_frame)
        self.overall_canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Tab 4: Data Table
        table_frame = ttk.Frame(self.notebook)
        self.notebook.add(table_frame, text='   📋 Results Table   ')
        
        # Treeview for results
        columns = ('Chromosome', 'Actual WPS', 'Predicted WPS', 'Residual', 'Z-Score', 'Probability', 'Status')
        self.tree = ttk.Treeview(table_frame, columns=columns, show='headings',
                                height=20)
        
        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=100, anchor='center')
        
        scrollbar = ttk.Scrollbar(table_frame, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        
        self.tree.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
    def load_model(self):
        """Load the trained model"""
        try:
            if os.path.exists(self.model_path):
                self.model = joblib.load(self.model_path)
                print(f"Model loaded from {self.model_path}")
            else:
                print(f"Model file not found: {self.model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            
    def load_patient_file(self):
        """Open file dialog and load patient data"""
        filetypes = [
            ('All Supported', '*.csv *.tsv *.txt'),
            ('CSV files', '*.csv'),
            ('TSV files', '*.tsv'),
            ('Text files', '*.txt')
        ]
        
        filepath = filedialog.askopenfilename(filetypes=filetypes)
        
        if filepath:
            try:
                # Detect separator
                if filepath.endswith('.tsv'):
                    self.patient_data = pd.read_csv(filepath, sep=r'\s+', on_bad_lines='skip')
                else:
                    try:
                        self.patient_data = pd.read_csv(filepath, sep=',')
                    except:
                        self.patient_data = pd.read_csv(filepath, sep=None, engine='python')
                
                # Clean data
                if 'Chrom' in self.patient_data.columns:
                    self.patient_data['Chrom'] = self.patient_data['Chrom'].astype(str).str.replace('chr', '')
                
                for col in ['NP_start', 'NP_end', 'NP_length', 'WPS_median']:
                    if col in self.patient_data.columns:
                        self.patient_data[col] = pd.to_numeric(self.patient_data[col], errors='coerce')
                
                self.patient_data = self.patient_data.dropna(subset=['WPS_median', 'NP_length'])
                
                filename = os.path.basename(filepath)
                self.current_filename = filename
                self.file_label.config(text=f"✓ {filename}\n({len(self.patient_data)} records)")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load file:\n{e}")
                
    def analyze_data(self):
        """Run trisomy detection analysis"""
        if self.model is None:
            messagebox.showerror("Error", "Model not loaded!")
            return
            
        if self.patient_data is None:
            messagebox.showerror("Error", "Please load a patient file first!")
            return
            
        try:
            features = ['NP_length', 'NP_start']
            X = self.patient_data[features]
            y_actual = self.patient_data['WPS_median']
            
            # Predict
            y_pred = self.model.predict(X)
            residuals = y_actual - y_pred
            
            self.patient_data['Predicted_WPS'] = y_pred
            self.patient_data['Residual'] = residuals
            
            # Analyze per chromosome
            results = []
            for chrom, group in self.patient_data.groupby('Chrom'):
                mean_res = group['Residual'].mean()
                std_res = group['Residual'].std()
                actual_wps = group['WPS_median'].mean()
                predicted_wps = group['Predicted_WPS'].mean()
                count = len(group)
                results.append({
                    'Chromosome': chrom,
                    'Mean_Residual': mean_res,
                    'Std_Residual': std_res,
                    'Actual_WPS': actual_wps,
                    'Predicted_WPS': predicted_wps,
                    'Count': count
                })
            
            self.results_df = pd.DataFrame(results)
            
            # Calculate Z-scores
            global_mean = self.results_df['Mean_Residual'].mean()
            global_std = self.results_df['Mean_Residual'].std()
            self.results_df['Z_Score'] = (self.results_df['Mean_Residual'] - global_mean) / global_std
            
            # Calculate Trisomy Probability from Z-scores
            # Only significant when |Z| > 2 (statistical threshold for anomaly)
            # Probability should be low for normal samples and high only for true anomalies
            def calculate_trisomy_prob(z):
                abs_z = abs(z)
                if abs_z <= 1.5:
                    # Normal range - very low probability
                    return abs_z * 0.1  # 0-15% for Z in range [0, 1.5]
                elif abs_z <= 2.0:
                    # Borderline - moderate probability  
                    return 0.15 + (abs_z - 1.5) * 0.5  # 15-40% for Z in range [1.5, 2.0]
                elif abs_z <= 2.5:
                    # Elevated - concerning
                    return 0.40 + (abs_z - 2.0) * 0.6  # 40-70% for Z in range [2.0, 2.5]
                elif abs_z <= 3.0:
                    # High risk
                    return 0.70 + (abs_z - 2.5) * 0.5  # 70-95% for Z in range [2.5, 3.0]
                else:
                    # Very high - definite anomaly
                    return min(0.95 + (abs_z - 3.0) * 0.02, 0.99)  # 95-99%
            
            self.results_df['Trisomy_Prob'] = self.results_df['Z_Score'].apply(calculate_trisomy_prob)
            
            # Sort by chromosome
            try:
                self.results_df['Chrom_Int'] = pd.to_numeric(self.results_df['Chromosome'], errors='coerce')
                self.results_df = self.results_df.sort_values('Chrom_Int').drop(columns=['Chrom_Int'])
            except:
                pass
            
            # Update visualization
            self.update_chart()
            self.update_probability_chart()
            self.update_overall_chart()
            self.update_table()
            self.update_summary()
            
        except Exception as e:
            messagebox.showerror("Analysis Error", f"Error during analysis:\n{e}")
            
    def update_chart(self):
        """Update the anomaly chart"""
        self.ax.clear()
        
        chromosomes = self.results_df['Chromosome'].astype(str).tolist()
        z_scores = self.results_df['Z_Score'].tolist()
        
        # Color bars based on anomaly status: RED for anomaly, GREEN for normal
        colors = ['#e94560' if abs(z) > 2 else '#4ecca3' for z in z_scores]
        
        bars = self.ax.bar(chromosomes, z_scores, color=colors, edgecolor=self.colors['text_dim'])
        
        # Threshold lines
        self.ax.axhline(2.0, color=self.colors['warning'], linestyle='--', alpha=0.7, label='Threshold')
        self.ax.axhline(-2.0, color=self.colors['warning'], linestyle='--', alpha=0.7)
        
        self.ax.set_xlabel('Chromosome', color=self.colors['text'], fontsize=12)
        self.ax.set_ylabel('Anomaly Score (Z)', color=self.colors['text'], fontsize=12)
        self.ax.set_title('Chromosome Anomaly Detection', color=self.colors['text'], fontsize=14, fontweight='bold')
        
        self.ax.tick_params(axis='x', rotation=45, colors=self.colors['text'])
        self.ax.tick_params(axis='y', colors=self.colors['text'])
        
        self.fig.tight_layout()
        self.canvas.draw()
        
    def update_probability_chart(self):
        """Update the probability prediction chart"""
        self.prob_ax.clear()
        
        chromosomes = self.results_df['Chromosome'].astype(str).tolist()
        probabilities = (self.results_df['Trisomy_Prob'] * 100).tolist()  # Convert to percentage
        
        # Color bars based on probability: gradient from green (low) to red (high)
        colors = []
        for p in probabilities:
            if p >= 95:  # High probability of trisomy
                colors.append('#e94560')  # Red
            elif p >= 80:
                colors.append('#ff6b6b')  # Light red
            elif p >= 50:
                colors.append('#ffc107')  # Yellow/warning
            else:
                colors.append('#4ecca3')  # Green (normal)
        
        bars = self.prob_ax.bar(chromosomes, probabilities, color=colors, 
                                edgecolor=self.colors['text_dim'], alpha=0.9)
        
        # Add value labels on bars
        for bar, prob in zip(bars, probabilities):
            height = bar.get_height()
            self.prob_ax.text(bar.get_x() + bar.get_width()/2., height,
                             f'{prob:.1f}%', ha='center', va='bottom',
                             color=self.colors['text'], fontsize=8, fontweight='bold')
        
        # Threshold line at 95%
        self.prob_ax.axhline(95, color=self.colors['accent'], linestyle='--', 
                            alpha=0.7, label='High Risk (95%)', linewidth=2)
        
        self.prob_ax.set_xlabel('Chromosome', color=self.colors['text'], fontsize=12)
        self.prob_ax.set_ylabel('Trisomy Probability (%)', color=self.colors['text'], fontsize=12)
        self.prob_ax.set_title('Trisomy Prediction Probability per Chromosome', 
                              color=self.colors['text'], fontsize=14, fontweight='bold')
        self.prob_ax.set_ylim(0, 105)  # 0-100% with some padding
        
        self.prob_ax.tick_params(axis='x', rotation=45, colors=self.colors['text'])
        self.prob_ax.tick_params(axis='y', colors=self.colors['text'])
        self.prob_ax.legend(loc='upper right', facecolor=self.colors['bg_medium'], 
                           labelcolor=self.colors['text'])
        
        self.prob_fig.tight_layout()
        self.prob_canvas.draw()
        
    def update_overall_chart(self):
        """Update the overall patient risk chart with modern design"""
        self.overall_fig.clear()
        
        # Create a figure with two subplots - gauge on top, details below
        gs = self.overall_fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.3)
        ax_gauge = self.overall_fig.add_subplot(gs[0])
        ax_info = self.overall_fig.add_subplot(gs[1])
        
        ax_gauge.set_facecolor(self.colors['bg_dark'])
        ax_info.set_facecolor(self.colors['bg_dark'])
        
        # Calculate overall patient trisomy risk
        max_prob = self.results_df['Trisomy_Prob'].max() * 100
        avg_prob = self.results_df['Trisomy_Prob'].mean() * 100
        max_z = self.results_df['Z_Score'].abs().max()
        
        # Find anomaly chromosomes
        anomaly_chroms = self.results_df[self.results_df['Z_Score'].abs() > 2]['Chromosome'].tolist()
        num_anomalies = len(anomaly_chroms)
        
        # Determine risk level and colors
        if max_prob >= 95:
            risk_level = "HIGH RISK"
            main_color = '#e94560'
            risk_description = "⚠️ TRISOMY DETECTED"
            bg_glow = '#e9456030'
        elif max_prob >= 80:
            risk_level = "ELEVATED"
            main_color = '#ff6b6b'
            risk_description = "Further Testing Recommended"
            bg_glow = '#ff6b6b30'
        elif max_prob >= 50:
            risk_level = "MODERATE"
            main_color = '#ffc107'
            risk_description = "Monitor Closely"
            bg_glow = '#ffc10730'
        else:
            risk_level = "LOW RISK"
            main_color = '#4ecca3'
            risk_description = "✓ No Significant Anomalies"
            bg_glow = '#4ecca330'
        
        # ===== SEMI-CIRCULAR GAUGE =====
        # Create the background arc (full semi-circle with gradient zones)
        theta_bg = np.linspace(0, np.pi, 100)
        
        # Draw colored zone arcs (Low -> Moderate -> Elevated -> High)
        zone_colors = ['#4ecca3', '#ffc107', '#ff6b6b', '#e94560']
        zone_bounds = [0, 50, 80, 95, 100]
        
        for i, (start, end) in enumerate(zip(zone_bounds[:-1], zone_bounds[1:])):
            theta_start = np.pi * (1 - end/100)
            theta_end = np.pi * (1 - start/100)
            theta_zone = np.linspace(theta_start, theta_end, 30)
            
            for j in range(len(theta_zone) - 1):
                ax_gauge.fill_between(
                    [np.cos(theta_zone[j]) * 0.7, np.cos(theta_zone[j+1]) * 0.7,
                     np.cos(theta_zone[j+1]) * 1.0, np.cos(theta_zone[j]) * 1.0],
                    [np.sin(theta_zone[j]) * 0.7, np.sin(theta_zone[j+1]) * 0.7,
                     np.sin(theta_zone[j+1]) * 1.0, np.sin(theta_zone[j]) * 1.0],
                    color=zone_colors[i], alpha=0.3
                )
        
        # Draw the filled portion (current risk)
        theta_fill = np.linspace(np.pi, np.pi * (1 - max_prob/100), 50)
        for j in range(len(theta_fill) - 1):
            ax_gauge.fill_between(
                [np.cos(theta_fill[j]) * 0.72, np.cos(theta_fill[j+1]) * 0.72,
                 np.cos(theta_fill[j+1]) * 0.98, np.cos(theta_fill[j]) * 0.98],
                [np.sin(theta_fill[j]) * 0.72, np.sin(theta_fill[j+1]) * 0.72,
                 np.sin(theta_fill[j+1]) * 0.98, np.sin(theta_fill[j]) * 0.98],
                color=main_color, alpha=0.9
            )
        
        # Draw gauge outline
        theta_outline = np.linspace(0, np.pi, 100)
        ax_gauge.plot(np.cos(theta_outline) * 1.0, np.sin(theta_outline) * 1.0, 
                     color=self.colors['text_dim'], linewidth=2, alpha=0.5)
        ax_gauge.plot(np.cos(theta_outline) * 0.7, np.sin(theta_outline) * 0.7, 
                     color=self.colors['text_dim'], linewidth=2, alpha=0.5)
        
        # Draw needle
        needle_angle = np.pi * (1 - max_prob/100)
        ax_gauge.annotate('', xy=(np.cos(needle_angle) * 0.85, np.sin(needle_angle) * 0.85),
                         xytext=(0, 0),
                         arrowprops=dict(arrowstyle='->', color='white', lw=3))
        ax_gauge.scatter([0], [0], s=150, color='white', zorder=10)
        
        # Add zone labels
        ax_gauge.text(-0.85, 0.1, "LOW", ha='center', fontsize=9, color='#4ecca3', fontweight='bold')
        ax_gauge.text(-0.4, 0.75, "MOD", ha='center', fontsize=9, color='#ffc107', fontweight='bold')
        ax_gauge.text(0.4, 0.75, "ELEV", ha='center', fontsize=9, color='#ff6b6b', fontweight='bold')
        ax_gauge.text(0.85, 0.1, "HIGH", ha='center', fontsize=9, color='#e94560', fontweight='bold')
        
        # Center text
        ax_gauge.text(0, 0.35, f"{max_prob:.1f}%", ha='center', va='center',
                     fontsize=42, fontweight='bold', color=main_color)
        ax_gauge.text(0, 0.08, "TRISOMY PROBABILITY", ha='center', va='center',
                     fontsize=10, color=self.colors['text_dim'])
        
        # Risk level badge
        ax_gauge.text(0, -0.25, risk_level, ha='center', va='center',
                     fontsize=22, fontweight='bold', color=main_color,
                     bbox=dict(boxstyle='round,pad=0.3', facecolor=bg_glow, 
                              edgecolor=main_color, linewidth=2))
        
        ax_gauge.set_xlim(-1.3, 1.3)
        ax_gauge.set_ylim(-0.5, 1.2)
        ax_gauge.set_aspect('equal')
        ax_gauge.axis('off')
        ax_gauge.set_title('🧬 PATIENT TRISOMY RISK ASSESSMENT', 
                          color=self.colors['text'], fontsize=16, fontweight='bold', pad=10)
        
        # ===== INFO PANEL =====
        ax_info.axis('off')
        
        # Create info boxes
        info_text = f"""
{risk_description}

📊 Statistics:  Max Risk: {max_prob:.1f}%  |  Avg Risk: {avg_prob:.1f}%  |  Max Z-Score: {max_z:.2f}
🧬 Anomalies:  {num_anomalies} chromosome(s) detected  {('→ Chr ' + ', '.join(str(c) for c in anomaly_chroms)) if anomaly_chroms else ''}
"""
        ax_info.text(0.5, 0.5, info_text, ha='center', va='center',
                    fontsize=11, color=self.colors['text'],
                    transform=ax_info.transAxes,
                    bbox=dict(boxstyle='round,pad=0.5', facecolor=self.colors['bg_medium'],
                             edgecolor=self.colors['text_dim'], alpha=0.8))
        
        self.overall_fig.set_facecolor(self.colors['bg_dark'])
        self.overall_fig.tight_layout()
        self.overall_canvas.draw()
        
    def update_table(self):
        """Update the results table"""
        # Clear existing
        for item in self.tree.get_children():
            self.tree.delete(item)
        
        # Add new data
        for _, row in self.results_df.iterrows():
            z = row['Z_Score']
            status = "⚠️ ANOMALY" if abs(z) > 2 else "✓ Normal"
            
            self.tree.insert('', 'end', values=(
                row['Chromosome'],
                f"{row['Actual_WPS']:.3f}",
                f"{row['Predicted_WPS']:.3f}",
                f"{row['Mean_Residual']:.3f}",
                f"{z:.3f}",
                f"{row['Trisomy_Prob']*100:.1f}%",
                status
            ))
            
    def update_summary(self):
        """Update the summary panel"""
        anomalies = self.results_df[self.results_df['Z_Score'].abs() > 2]
        
        if len(anomalies) > 0:
            chrom_list = ', '.join(anomalies['Chromosome'].astype(str).tolist())
            summary = f"🚨 DETECTED!\n\nChromosome(s): {chrom_list}\n\n"
            summary += f"Highest Z-Score: {anomalies['Z_Score'].max():.2f}"
            self.summary_label.config(text=summary, foreground=self.colors['accent'])
        else:
            self.summary_label.config(text="✓ No anomalies detected\n\nAll chromosomes within normal range.",
                                     foreground=self.colors['success'])
            
    def export_results(self):
        """Export results to CSV"""
        if self.results_df is None:
            messagebox.showwarning("Warning", "No results to export. Run analysis first.")
            return
            
        # Generate default filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = "trisomy_analysis"
        if hasattr(self, 'current_filename') and self.current_filename:
            base_name = os.path.splitext(self.current_filename)[0]
            
        default_name = f"{base_name}_results_{timestamp}.csv"

        filepath = filedialog.asksaveasfilename(
            defaultextension='.csv',
            filetypes=[('CSV files', '*.csv')],
            initialdir=self.registration_dir,
            initialfile=default_name
        )
        
        if filepath:
            self.results_df.to_csv(filepath, index=False)
            self.results_df.to_csv(filepath, index=False)
            messagebox.showinfo("Success", f"Results exported to:\n{filepath}")

    def save_graphs(self):
        """Save the visualization graphs to images"""
        if self.results_df is None:
            messagebox.showwarning("Warning", "No analysis to save. Run analysis first.")
            return

        # Generate default base name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = "trisomy_analysis"
        if hasattr(self, 'current_filename') and self.current_filename:
            base_name = os.path.splitext(self.current_filename)[0]

        try:
            # Save Anomaly Chart
            anomaly_path = os.path.join(self.registration_dir, f"{base_name}_anomaly_chart_{timestamp}.png")
            self.fig.savefig(anomaly_path, facecolor=self.fig.get_facecolor(), bbox_inches='tight')

            # Save Probability Chart
            prob_path = os.path.join(self.registration_dir, f"{base_name}_probability_chart_{timestamp}.png")
            self.prob_fig.savefig(prob_path, facecolor=self.prob_fig.get_facecolor(), bbox_inches='tight')

            # Save Overall Risk Chart
            risk_path = os.path.join(self.registration_dir, f"{base_name}_overall_risk_{timestamp}.png")
            self.overall_fig.savefig(risk_path, facecolor=self.overall_fig.get_facecolor(), bbox_inches='tight')

            messagebox.showinfo("Success", f"Graphs saved to:\n{self.registration_dir}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save graphs:\n{e}")


def main():
    root = tk.Tk()
    app = TrisomyDetectorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
