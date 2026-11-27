Put your project files here; the dashboard picks them up automatically.

  S2_2023_cloud_masked.tif     imagery   (a 4-digit year in the name is used for the time series)
  S2_2019_cloud_masked.tif     baseline imagery -> enables change detection
  pred_2023_probability.tif    model prediction mask (0-1, 0/1 or 0-255)
  ref_2023_truth.tif           reference mask (names containing ref / truth / label / gt)
  metrics.json                 iou, f1, precision, recall, accuracy, confusion_matrix
  training_log.csv             needs an "epoch" column plus loss / score columns

Anything you upload in the sidebar works the same way.
