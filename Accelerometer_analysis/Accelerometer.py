import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_and_preprocess_data(filepath):
    """
    Load accelerometer data and preprocess it
    """
    print(f"Loading data from: {filepath}")
    
    # Try different methods to load the data
    try:
        # First, let's read a sample to understand the format
        with open(filepath, 'r') as f:
            first_line = f.readline().strip()
            second_line = f.readline().strip()
        
        print(f"First line sample: {first_line[:100]}...")
        print(f"Second line sample: {second_line[:100]}...")
        
        # Count commas in the first line
        comma_count = first_line.count(',')
        print(f"Number of commas in first line: {comma_count}")
        
        # If there are exactly 4 commas, it's 5 columns separated by commas
        if comma_count == 4:
            print("Detected comma-separated format with 5 columns")
            df = pd.read_csv(filepath, header=None, 
                           names=['timestamp1', 'timestamp2', 'ax', 'ay', 'az'])
        else:
            # Try space/tab separated
            print("Trying space/tab separated format...")
            df = pd.read_csv(filepath, sep='\s+', header=None,
                           names=['timestamp1', 'timestamp2', 'ax', 'ay', 'az'])
    
    except Exception as e:
        print(f"Error loading with standard methods: {e}")
        print("Trying manual parsing...")
        
        # Manual parsing as fallback
        data = []
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    # Split by any whitespace or comma
                    parts = [p for p in line.replace(',', ' ').split() if p]
                    if len(parts) >= 5:
                        try:
                            # Take first 5 values
                            row = [float(p) for p in parts[:5]]
                            data.append(row)
                        except ValueError:
                            continue
        
        df = pd.DataFrame(data, columns=['timestamp1', 'timestamp2', 'ax', 'ay', 'az'])
    
    print("\n=== DATA OVERVIEW ===")
    print(f"Total samples: {len(df)}")
    print(f"Data shape: {df.shape}")
    
    # Check data types
    print("\n=== DATA TYPES ===")
    print(df.dtypes)
    
    # Display first few rows properly
    print("\n=== FIRST 5 ROWS ===")
    pd.set_option('display.float_format', '{:.6f}'.format)
    print(df.head())
    
    print("\n=== DATA STATISTICS ===")
    print(df[['ax', 'ay', 'az']].describe())
    
    # Convert timestamps to numeric if they're strings
    for col in ['timestamp1', 'timestamp2']:
        if df[col].dtype == 'object':
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Check for NaN values
    print(f"\n=== MISSING VALUES ===")
    print(df.isnull().sum())
    
    # Remove rows with NaN in acceleration columns
    initial_count = len(df)
    df = df.dropna(subset=['ax', 'ay', 'az'])
    print(f"\nRemoved {initial_count - len(df)} rows with NaN values")
    print(f"Remaining samples: {len(df)}")
    
    # Create a proper timestamp
    # Your first timestamp column appears to be milliseconds since epoch
    print(f"\nTimestamp1 range: {df['timestamp1'].min():.0f} to {df['timestamp1'].max():.0f}")
    print(f"Timestamp2 range: {df['timestamp2'].min():.0f} to {df['timestamp2'].max():.0f}")
    
    # Use the first timestamp as main timestamp
    # Convert from milliseconds to seconds for easier handling
    df['timestamp_ms'] = df['timestamp1']
    df['datetime'] = pd.to_datetime(df['timestamp_ms'], unit='ms')
    
    # Create relative time in seconds from start
    df['relative_time'] = (df['datetime'] - df['datetime'].min()).dt.total_seconds()
    
    # Calculate time differences between samples
    time_diffs = np.diff(df['relative_time'])
    if len(time_diffs) > 0:
        avg_sample_rate = 1 / np.mean(time_diffs)
        print(f"\nAverage sample rate: {avg_sample_rate:.2f} Hz")
        print(f"Average time between samples: {np.mean(time_diffs):.6f} seconds")
    
    # Calculate magnitude of acceleration
    df['magnitude'] = np.sqrt(df['ax']**2 + df['ay']**2 + df['az']**2)
    
    # Calculate gravity component (assuming device is mostly stationary between movements)
    gravity_estimate = df['magnitude'].median()
    print(f"\nEstimated gravity magnitude: {gravity_estimate:.4f} m/s²")
    
    # Calculate moving averages for smoothing
    window_size = min(10, len(df) // 100)  # Adaptive window size
    if window_size < 3:
        window_size = 3
    
    df['ax_smooth'] = df['ax'].rolling(window=window_size, center=True).mean()
    df['ay_smooth'] = df['ay'].rolling(window=window_size, center=True).mean()
    df['az_smooth'] = df['az'].rolling(window=window_size, center=True).mean()
    df['mag_smooth'] = df['magnitude'].rolling(window=window_size, center=True).mean()
    
    # Fill NaN values at edges - COMPATIBILITY FIX
    # For older pandas versions
    for col in ['ax_smooth', 'ay_smooth', 'az_smooth', 'mag_smooth']:
        # First forward fill, then backward fill
        df[col] = df[col].ffill().bfill()
    
    return df

def plot_time_series(df):
    """
    Plot time series of accelerometer data
    """
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    
    # Plot raw acceleration components
    axes[0].plot(df['relative_time'], df['ax'], 'b-', alpha=0.3, label='ax (raw)', linewidth=0.5)
    axes[0].plot(df['relative_time'], df['ax_smooth'], 'b-', label='ax (smoothed)', linewidth=1.5)
    axes[0].set_ylabel('ax (m/s²)')
    axes[0].set_title('X-axis Acceleration (Lateral Movement)')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(df['relative_time'], df['ay'], 'g-', alpha=0.3, label='ay (raw)', linewidth=0.5)
    axes[1].plot(df['relative_time'], df['ay_smooth'], 'g-', label='ay (smoothed)', linewidth=1.5)
    axes[1].set_ylabel('ay (m/s²)')
    axes[1].set_title('Y-axis Acceleration (Vertical Movement)')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(df['relative_time'], df['az'], 'r-', alpha=0.3, label='az (raw)', linewidth=0.5)
    axes[2].plot(df['relative_time'], df['az_smooth'], 'r-', label='az (smoothed)', linewidth=1.5)
    axes[2].set_ylabel('az (m/s²)')
    axes[2].set_title('Z-axis Acceleration (Forward-Backward Movement)')
    axes[2].legend(loc='upper right')
    axes[2].grid(True, alpha=0.3)
    
    # Plot magnitude
    axes[3].plot(df['relative_time'], df['magnitude'], 'purple', alpha=0.3, 
                 label='Magnitude (raw)', linewidth=0.5)
    axes[3].plot(df['relative_time'], df['mag_smooth'], 'purple', 
                 label='Magnitude (smoothed)', linewidth=1.5)
    axes[3].set_xlabel('Time (seconds)')
    axes[3].set_ylabel('Magnitude (m/s²)')
    axes[3].set_title('Acceleration Magnitude (Total Movement Intensity)')
    axes[3].legend(loc='upper right')
    axes[3].grid(True, alpha=0.3)
    
    plt.suptitle('Accelerometer Time Series Analysis - Eating Activity', fontsize=16, y=0.98)
    plt.tight_layout()
    plt.savefig('time_series.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_simple_analysis(df):
    """
    Simple analysis plots for quick insights
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Magnitude over time
    axes[0, 0].plot(df['relative_time'], df['magnitude'], 'b-', linewidth=1)
    axes[0, 0].set_xlabel('Time (seconds)')
    axes[0, 0].set_ylabel('Acceleration Magnitude (m/s²)')
    axes[0, 0].set_title('Total Acceleration Over Time')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Histogram of magnitude
    axes[0, 1].hist(df['magnitude'], bins=50, alpha=0.7, color='green', edgecolor='black')
    axes[0, 1].set_xlabel('Acceleration Magnitude (m/s²)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Distribution of Acceleration Magnitude')
    axes[0, 1].axvline(x=9.8, color='r', linestyle='--', label='Earth Gravity (9.8 m/s²)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 2D plot of X vs Y acceleration
    scatter = axes[1, 0].scatter(df['ax'], df['ay'], c=df['relative_time'], 
                                 cmap='viridis', alpha=0.5, s=1)
    axes[1, 0].set_xlabel('ax (m/s²)')
    axes[1, 0].set_ylabel('ay (m/s²)')
    axes[1, 0].set_title('X vs Y Acceleration (Colored by Time)')
    axes[1, 0].grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=axes[1, 0], label='Time (seconds)')
    
    # 4. Simple peak detection
    # Find peaks in magnitude
    from scipy.signal import find_peaks
    
    # Use smoothed magnitude for peak detection
    peaks, properties = find_peaks(df['mag_smooth'].values, 
                                   height=df['mag_smooth'].mean() + df['mag_smooth'].std(),
                                   distance=50)  # Minimum distance between peaks
    
    axes[1, 1].plot(df['relative_time'], df['mag_smooth'], 'b-', label='Smoothed Magnitude', linewidth=1)
    axes[1, 1].plot(df['relative_time'].iloc[peaks], df['mag_smooth'].iloc[peaks], 
                    'ro', label=f'Peaks ({len(peaks)})', markersize=4)
    axes[1, 1].set_xlabel('Time (seconds)')
    axes[1, 1].set_ylabel('Acceleration Magnitude (m/s²)')
    axes[1, 1].set_title(f'Movement Detection - Found {len(peaks)} Peaks')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Accelerometer Data Analysis - Quick Insights', fontsize=16, y=0.98)
    plt.tight_layout()
    plt.savefig('simple_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return peaks

def export_statistics(df, peaks):
    """
    Export key statistics to a text file
    """
    with open('analysis_summary.txt', 'w') as f:
        f.write("=== ACCELEROMETER DATA ANALYSIS SUMMARY ===\n\n")
        
        f.write(f"Total samples: {len(df)}\n")
        f.write(f"Time duration: {df['relative_time'].max() - df['relative_time'].min():.2f} seconds\n")
        f.write(f"Sampling rate: {1/np.mean(np.diff(df['relative_time'])):.2f} Hz\n\n")
        
        f.write("=== ACCELERATION STATISTICS ===\n")
        stats = df[['ax', 'ay', 'az', 'magnitude']].describe()
        f.write(stats.to_string())
        f.write("\n\n")
        
        f.write("=== MOVEMENT DETECTION ===\n")
        f.write(f"Total movements detected: {len(peaks)}\n")
        if len(peaks) > 1:
            time_between_movements = np.diff(df['relative_time'].iloc[peaks])
            f.write(f"Average time between movements: {np.mean(time_between_movements):.2f} seconds\n")
            f.write(f"Movements per minute: {60/np.mean(time_between_movements):.1f}\n")
        
        f.write("\n=== INTERPRETATION ===\n")
        f.write("For eating activity monitoring:\n")
        f.write("1. Look for periodic peaks in acceleration magnitude\n")
        f.write("2. Typical eating frequency: 0.5-1.5 Hz (30-90 bites/minute)\n")
        f.write("3. Gravity should be around 9.8 m/s² when stationary\n")
        f.write("4. Y-axis typically shows most variation during eating\n")
    
    print("\nSummary exported to: analysis_summary.txt")

def main():
    """
    Main function to run all analyses
    """
    # CHANGE THIS LINE TO YOUR ACTUAL FILENAME
    filepath = "accel.csv"  # <-- CHANGE THIS TO YOUR ACTUAL FILENAME
    
    print("=" * 70)
    print("ACCELEROMETER DATA ANALYSIS FOR EATING ACTIVITY MONITORING")
    print("=" * 70)
    
    print("\n1. Loading and preprocessing data...")
    df = load_and_preprocess_data(filepath)
    
    if df is None or len(df) == 0:
        print("ERROR: No valid data found!")
        print("Please check that your data file exists and contains valid numbers.")
        return
    
    print("\n" + "=" * 70)
    print("2. Generating time series plots...")
    print("=" * 70)
    plot_time_series(df)
    
    print("\n" + "=" * 70)
    print("3. Generating comprehensive analysis...")
    print("=" * 70)
    peaks = plot_simple_analysis(df)
    
    print("\n" + "=" * 70)
    print("4. Exporting statistics...")
    print("=" * 70)
    export_statistics(df, peaks)
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE!")
    print("=" * 70)
    print("\nGenerated files:")
    print("1. time_series.png - Detailed time series plots")
    print("2. simple_analysis.png - Quick insights and peak detection")
    print("3. analysis_summary.txt - Statistical summary")
    
    print("\nNext steps:")
    print("1. Check if detected movements match eating frequency (~1-2 seconds between bites)")
    print("2. Look for patterns in the time series plots")
    print("3. Adjust peak detection threshold if needed")

if __name__ == "__main__":
    main()