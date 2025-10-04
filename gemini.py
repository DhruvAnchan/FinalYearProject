import pydicom
import numpy as np
from scipy.ndimage import zoom
import os
import vtk
from vtk.util import numpy_support
import nibabel as nib

# --- Configuration ---
# Target isotropic spacing is set to the smallest dimension (0.085mm)
TARGET_SPACING = 0.085 

# --- Function 1: DICOM Loading and Metadata Extraction (REAL IMPLEMENTATION) ---
def load_and_extract_metadata(folder_path):
    """
    Reads DBT DICOM files, sorts them by slice position, and extracts spacing.
    """
    print(f"Loading REAL DICOMs from {folder_path}...")
    
    # Get all .dcm files in the folder
    dcm_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.dcm')]
    if not dcm_files:
        raise FileNotFoundError(f"No DICOM files found in {folder_path}. Check the path.")
    
    # Read all files
    slices = [pydicom.dcmread(f) for f in dcm_files]
    
    # 1. Sort slices by Image Position (Patient) Z-coordinate
    # This ensures slices are stacked in the correct order (Z-axis).
    try:
        slices.sort(key=lambda s: s.ImagePositionPatient[2])
    except Exception as e:
        print(f"Warning: Could not sort by ImagePositionPatient[2]. Error: {e}")
        # Proceed without sorting, but this can lead to incorrect volume stacking
    
    # 2. Stack pixel arrays to form the 3D volume (Z, Y, X)
    volume_array = np.stack([s.pixel_array for s in slices], axis=0)
    
    # 3. Extract spacing (CRITICAL)
    # X and Y Spacing (Pixel Spacing)
    pixel_spacing_xy = slices[0].PixelSpacing[0] 
    
    # Z Spacing (Slice Thickness) - Calculated from position difference
    if len(slices) > 1:
        # Calculate the distance between the first two slices
        slice_thickness_z = abs(slices[1].ImagePositionPatient[2] - slices[0].ImagePositionPatient[2])
    else:
        # Fallback to reported Slice Thickness tag
        slice_thickness_z = slices[0].get('SliceThickness', 1.0) # Default to 1.0 if tag is missing
        
    # Spacing in Z, Y, X order
    original_spacing = np.array([slice_thickness_z, pixel_spacing_xy, pixel_spacing_xy])
    
    print(f"Original Volume Shape: {volume_array.shape}")
    print(f"Original Spacing (Z, Y, X) in mm: {original_spacing.round(4)}")

    return volume_array, original_spacing

# --- Function 2: Isotropic Resampling and Normalization ---
# (This remains unchanged as the core processing logic is correct)
def process_volume_for_analysis(volume, original_spacing, target_spacing):
    """ Corrects for Anisotropy and Normalizes Intensity (0 to 1). """
    print("\n--- Starting Isotropic Resampling ---")
    zoom_factors = original_spacing / target_spacing
    print(f"Calculated Zoom Factors (Z, Y, X): {zoom_factors.round(4)}")

    isotropic_volume = zoom(volume, zoom_factors, order=3)

    print("\n--- Starting Intensity Normalization ---")
    volume_min = isotropic_volume.min()
    volume_max = isotropic_volume.max()
    
    if volume_max != volume_min:
        normalized_volume = (isotropic_volume - volume_min) / (volume_max - volume_min)
    else:
        normalized_volume = isotropic_volume
    
    print(f"Normalized Volume Shape: {normalized_volume.shape}")
    print(f"Isotropic Volume size increased by a factor of: {normalized_volume.size / volume.size:.2f}")

    return normalized_volume.astype(np.float32)

# --- Function 3: NumPy Array to VTK Image Data ---
# (This remains unchanged)
def numpy_to_vtk_image(numpy_array, spacing, origin=(0.0, 0.0, 0.0)):
    """ Converts a 3D NumPy array into a vtkImageData object. """
    numpy_array = np.ascontiguousarray(numpy_array) 
    vtk_data_array = numpy_array.ravel()
    vtk_image = vtk.vtkImageData()
    vtk_image.SetDimensions(numpy_array.shape[2], numpy_array.shape[1], numpy_array.shape[0])
    
    if isinstance(spacing, (int, float)):
         vtk_image.SetSpacing(spacing, spacing, spacing)
    else:
         vtk_image.SetSpacing(spacing[2], spacing[1], spacing[0]) 
         
    vtk_image.SetOrigin(origin)
    scalar_array = vtk.vtkFloatArray()
    scalar_array.SetNumberOfComponents(1)
    scalar_array.SetNumberOfTuples(vtk_data_array.size)
    scalar_array.SetVoidArray(vtk_data_array, vtk_data_array.size, 1) 
    vtk_image.GetPointData().SetScalars(scalar_array)
    return vtk_image

# --- Function 4: Save VTK Image as Robust NIfTI (.nii.gz) ---
# (This remains unchanged)
def save_as_nifti(vtk_image, filename="dbt_isotropic_volume.nii.gz"):
    """ Saves the vtkImageData as a NIfTI file for visualization. """
    vtk_array = vtk_image.GetPointData().GetScalars()
    numpy_array = numpy_support.vtk_to_numpy(vtk_array)
    
    dims = vtk_image.GetDimensions() 
    volume_3d = numpy_array.reshape(dims[::-1]) 
    
    spacing_xyz = vtk_image.GetSpacing() 
    
    affine = np.array([
        [spacing_xyz[0], 0, 0, 0],   
        [0, spacing_xyz[1], 0, 0],   
        [0, 0, spacing_xyz[2], 0],   
        [0, 0, 0, 1]
    ])

    nifti_img = nib.Nifti1Image(volume_3d, affine)
    nib.save(nifti_img, filename)
    print(f"\n✅ Volume saved as {filename} (Ready for ITK-SNAP)")


# --- Main Execution ---
if __name__ == "__main__":
    
    # 🚨 CRITICAL: Ensure this path points to the folder containing your .dcm files
    dbt_folder = "C:\\Users\\dhruv\\Desktop\\Codes\\Final Year Project\\Patient Data"
    
    try:
        # STEP 1: Load Data
        volume_array, original_spacing = load_and_extract_metadata(dbt_folder)
        
        # STEP 2: Resample & Normalize
        final_3d_model_numpy = process_volume_for_analysis(
            volume_array, 
            original_spacing, 
            TARGET_SPACING
        )
        
        # STEP 3: Convert NumPy to VTK Image Data
        vtk_breast_volume = numpy_to_vtk_image(
            final_3d_model_numpy, 
            TARGET_SPACING
        )
        
        print("\n---------------------------------------------------")
        print("✅ VTK Volume Creation Complete.")

        # STEP 4: Save VTK Image as NIfTI for Visualization
        save_as_nifti(vtk_breast_volume)
        
    except FileNotFoundError as e:
        print(f"\nFATAL ERROR: {e}")
        print("Please verify that the 'dbt_folder' path is correct and contains .dcm files.")
    except Exception as e:
        print(f"\nAn unexpected error occurred during processing: {e}")