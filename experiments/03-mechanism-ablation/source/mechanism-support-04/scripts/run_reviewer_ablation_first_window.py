import run_reviewer_ablation_arm as worker
from paise.ablation_reviewer_feedback import FirstWindowReviewerExecutor

if __name__ == '__main__':
    worker.ReviewerExecutor = FirstWindowReviewerExecutor
    worker.main()
