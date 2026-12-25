
from src.registration import register_person
from src.database import initialize_database, get_registered_people
from src.face_recognition import recognize_faces

def main():

    initialize_database()

    while True:

        print("\n====================================")
        print("       FACE RECOGNITION SYSTEM")
        print("====================================")
        print("1. Register a new person")
        print("2. View registered people")
        print("3. Start Face Recognition")
        print("4. Exit")
        print("====================================")

        choice = input("Enter your choice: ").strip()

        if choice == "1":
            register_person()

        elif choice == "2":
            people = get_registered_people()

            if people:
                print("\nRegistered People:")
                for number, name in enumerate(people, start=1):
                    print(f"{number}. {name}")
            else:
                print("\nNo people registered yet.")

        elif choice == "3":
                recognize_faces()

        elif choice == "4":
            print("Exiting Face Recognition System.")
            break

        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
