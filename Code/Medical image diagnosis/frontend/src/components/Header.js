import React from 'react';
import brainIcon from '../assets/brain_icon.svg';

const Header = () => {
  return (
    <header className="bg-white shadow-md">
      <div className="container mx-auto px-4 py-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center">
            <img src={brainIcon} alt="MedScan.AI Logo" className="h-10 w-10 mr-3" />
            <div>
              <h1 className="text-2xl font-bold text-blue-600">MedScan.AI</h1>
              <p className="text-sm text-gray-600">Advanced Medical Image Diagnostics</p>
            </div>
          </div>
          
          <nav className="hidden md:flex space-x-6">
            <a href="/" className="text-gray-700 hover:text-blue-600 font-medium">Home</a>
          </nav>
          
          <div className="md:hidden">
            <button className="text-gray-700 hover:text-blue-600">
              <i className="fas fa-bars text-xl"></i>
            </button>
          </div>
        </div>
      </div>
    </header>
  );
};

export default Header;
