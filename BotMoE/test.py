import torch
from torch_geometric.loader import NeighborLoader
from sample_utils import get_train_data, calc_metrics, get_test_data
from utils import *
import pandas as pd
from tqdm import tqdm
import pickle


if __name__ == '__main__':
    logger = set_logger('test.log', exp_name="load&eval", root='artifacts/logs/')
    logger.info("Starting test.py")

    device   = 'cuda'

    # Load test model
    model_path = '/home/hice1/yabdelhafeez3/scratch/cu116/acc_0.8748_seed_800893797.pth'
    model = torch.load(model_path, map_location=device)
    model.eval().to(device)
    model_name = model_path.split("/")[-1]
    print("testing model: ", model_name)

    logger.info("Model loaded and set to evaluation mode")

    # Load data and build test loader
    data = get_test_data('US-24-revised_id_conversion')
    test_loader = NeighborLoader(
        data,
        num_neighbors=[256] * 2,
        batch_size=1024,
        input_nodes=data.test_idx
    )
    logger.info(f"Test loader creted (|test set|={len(data.test_idx)})")

    # Run inference
    all_preds_list = []
    all_user_ids_list = []
    with open('user_ids.pkl', 'rb') as f:
        user_ids = pickle.load(f)
    user_ids_np = np.array(user_ids, dtype=str)

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating", unit="batch"):
            batch = batch.to(device)
            batch.num_property_embedding = torch.nan_to_num(batch.num_property_embedding, nan=0.0)
            batch.num_for_h = torch.nan_to_num(batch.num_for_h, nan=0.0)

            out, _ = model(
                batch.des_embedding,
                batch.tweet_embedding,
                batch.num_property_embedding,
                batch.cat_property_embedding,
                batch.num_for_h,
                batch.edge_index,
                batch.edge_type,
                slice_limit= None
            )



            all_node_global_ids = batch.test_idx           #(targets + neighbors)
            seed_node_global_ids = batch.input_id          # seed nodes only (batch size)

            #actual user IDs corresponding to all nodes in batch
            batch_node_user_ids = user_ids_np[all_node_global_ids.cpu().numpy()]
            seed_node_user_ids = user_ids_np[seed_node_global_ids.cpu().numpy()]

            #mask: True for nodes in batch_node_user_ids that are seed nodes
            mask = np.isin(batch_node_user_ids, seed_node_user_ids)

            #select predictions for seed nodes only using mask
            seed_node_preds = out[mask]
            seed_node_user_ids = batch_node_user_ids[mask]

            all_preds_list.append(seed_node_preds)
            all_user_ids_list.append(seed_node_user_ids)
        logger.info("Evaluation complete")

    pred = torch.cat(all_preds_list)
    pred_np = pred.cpu().numpy()
    probs = torch.nn.functional.softmax(pred, dim=1)
    node_ids_np = np.concatenate(all_user_ids_list)


    logits_np = pred.cpu().numpy().tolist()
    probs_np = probs.cpu().numpy().tolist()

    predictions = pred_np.argmax(axis=1)

    df = pd.DataFrame({
        'user_id': node_ids_np,
        'prediction': predictions,
        'logits': logits_np,
        'probabilities': probs_np
    })

    df.to_csv(f'artifacts/predictions/predictions_{model_name}.csv', index=False)
    logger.info(f"Predictions saved to artifacts/predictions/predictions_{model_name}.csv")
    print(f"Predictions saved to artifacts/predictions/predictions_{model_name}.csv")
