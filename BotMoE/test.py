import torch
from torch_geometric.loader import NeighborLoader
from sample_utils import get_train_data, calc_metrics
from utils import *


if __name__ == '__main__':
    logger = set_logger('test.log', exp_name="load&eval", root='artifacts/logs/')
    logger.info("Starting test.py")

    device   = 'cpu'

    # Load test model
    model = torch.load('artifacts/models/AllInOne1_rgcn_rgt_gcn/test.pth', map_location=device)
    model.eval().to(device)
    logger.info("Model loaded and set to evaluation mode")

    # Load data and build test loader
    data = get_train_data('Twibot-20')
    test_loader = NeighborLoader(
        data,
        num_neighbors=[256] * 2,
        batch_size=1024,
        input_nodes=data.test_idx
    )
    logger.info(f"Test loader creted (|test set|={len(data.test_idx)})")

    # Run evaluation
    all_labels, all_preds = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            out, _ = model(
                batch.des_embedding,
                batch.tweet_embedding,
                batch.num_property_embedding,
                batch.cat_property_embedding,
                batch.num_for_h,
                batch.edge_index,
                batch.edge_type
            )
            n = batch.batch_size
            all_preds .append(out[:n])
            all_labels.append(batch.y[:n])
    logger.info("Evaluation complete")

    y, pred = torch.cat(all_labels), torch.cat(all_preds)
    metrics, summary = calc_metrics(y, pred)
    logger.info("Test results:" + summary)
    print("Test results:" + summary)
