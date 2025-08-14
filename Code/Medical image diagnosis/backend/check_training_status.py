from utils.model_training import get_job_status, get_all_jobs_status

def check_training_status():
    print("\n--- Check Training Job Status ---")

    # Ask the user for a specific Job ID or to view all jobs
    print("1. Check a specific job by Job ID")
    print("2. View all training jobs")
    choice = input("Enter your choice (1 or 2): ")

    if choice == "1":
        job_id = input("Enter the Job ID: ")
        job_status = get_job_status(job_id)
        if job_status:
            print(f"\nStatus of Job {job_id}: {job_status}")
        else:
            print(f"\nNo job found with Job ID: {job_id}")

    elif choice == "2":
        all_jobs_status = get_all_jobs_status()
        if all_jobs_status:
            print("\nAll Training Jobs Status:")
            for job in all_jobs_status:
                print(job)
        else:
            print("\nNo training jobs found.")

    else:
        print("\nInvalid choice. Please enter 1 or 2.")

if __name__ == "__main__":
    check_training_status()
